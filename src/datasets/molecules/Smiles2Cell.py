import torch
from jaxtyping import Float
from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit.Chem.rdchem import BondDir as BD, ChiralType, BondType
from rdkit.Chem.rdchem import BondStereo as BS
from rdkit.Chem.rdchem import BondType as BT
from rdkit.Chem.rdchem import HybridizationType
from toponetx import CellComplex
from torch_geometric.utils import one_hot, scatter


def compute_ring_features(ring: tuple[int], molecule: Chem.Mol) -> torch.Tensor:
    """
    Computes the features of a ring in a molecule as described in the method smiles2cell.
    :param ring: A tuple with the indices of the atoms in the ring.
    :param molecule: The RDKit molecule object.
    :return: A tensor with the features of the ring.
    """
    ring_atoms = [molecule.GetAtomWithIdx(idx) for idx in ring]
    ring_size = int(len(ring))
    is_aromatic = int(all(atom.GetIsAromatic() for atom in ring_atoms))
    has_heteroatom = int(any(atom.GetSymbol() not in ("C", "H") for atom in ring_atoms))
    is_saturated = int(
        all(
            atom.GetHybridization() == Chem.HybridizationType.SP3 for atom in ring_atoms
        )
    )
    return torch.tensor(
        [ring_size, is_aromatic, has_heteroatom, is_saturated], dtype=torch.long
    )


def smiles2cell_length(
    atoms_in_dataset: list[str], bonds_in_dataset: list[BondType]
) -> dict[int, int]:
    return {
        0: 13 + len(atoms_in_dataset),  # Atom features
        1: 17 + len(bonds_in_dataset),  # Bond features
        2: 4,  # Cell features
    }


def get_molecule_and_conformer(
    smiles: str, use_conformer: bool = False, conformer_max_attempts: int = 5000
) -> tuple[Chem.Mol, Chem.Conformer]:
    """
    Get the molecule and a conformer from a SMILES string.
    :param smiles: The SMILES string.
    :param use_conformer: If True, a conformer is generated. If False, the molecule is returned without a conformer.
    (conformer is None in the output)
    :param conformer_max_attempts: Maximum number of attempts to generate a conformer.
    :return: A tuple with the molecule and the conformer.
    """
    mol = Chem.MolFromSmiles(smiles)
    mh = Chem.AddHs(mol)
    if use_conformer:
        AllChem.EmbedMolecule(mh, maxAttempts=conformer_max_attempts)
        conf = mh.GetConformer()
    else:
        conf = None
    return mh, conf


def smiles2cell(
    smiles: str,
    use_positions: bool,
    atoms_in_dataset: list[str],
    bonds_in_dataset: list[BondType],
) -> CellComplex:
    r"""Converts a SMILES string into a cellular_data complex following
    the procedure described in the paper "E(n) Equivariant Topological Neural Networks"
    https://arxiv.org/abs/2405.15429 plus the extra features given in the ogb-lsc package. In particular,
    the features are:
    - Atom features (in the order appearing in the x tensor). Dtype: torch.float:
        type_idx: One-hot encoding of the atom type where the number to each atom is assigned as
        enumerate(atoms_in_dataset).
        Dim. values: len(atoms_in_dataset).
        atomic_number: Atomic number of the atom. Dim. values: 1.
        aromatic: 0 = False, 1 = True. Dim. values: 1.
        sp: 0 = False, 1 = True. Dim. values: 1.
        sp2: 0 = False, 1 = True. Dim. values: 1.
        sp3: 0 = False, 1 = True. Dim. values: 1.
        num_hs: Number of hydrogen atoms. Dim. values: 1.
        chirality: One-hot encoding of the chirality type where the number to each atom is assigned as
        {ChiralType.CHI_UNSPECIFIED: 0, ChiralType.CHI_TETRAHEDRAL_CW: 1, ChiralType.CHI_TETRAHEDRAL_CCW: 2,
         ChiralType.CHI_OTHER: 3}.
        Dim. values: 4.
        total_degree: Total degree of the atom. Dim. values: 1.
        formal_charge: Formal charge of the atom. Dim. values: 1.
        num_radical_electrons: Number of radical electrons. Dim. values: 1.

    - Bond features (in the order appearing in the x tensor). Dtype: torch.long:
        type_idx: One-hot encoding of the bond type where the number to each bond is assigned as
        enumerate(bonds_in_dataset). Dim. values: len(bonds_in_dataset).
        Dim. values: len(bonds_in_dataset).
        bond_stereo: One-hot encoding of the bond stereochemistry. Stereonone, stereoany, stereoz, stereoe, stereocis,
                     stereotrans, stereoatropcw, stereoatropccw. Dim. values: 8.
        bond_dir: One-hot encoding of the bond direction. None, Beginwedge, Begindash, Enddownright, Endupright,
        Eitherdouble, Unknown. Dim. values: 7
        is_conjugated: 0 = True, 1 = False
        is_in_ring: 0 = True, 1 = False

    - Cell features (in the order appearing in the x tensor). Cells are obtained by adding 2-cells that represent
    cycles of length 3 or more in the molecular graph. Dtype: torch.long.
      ring_size: Cycle size.
      is_aromatic: 1 if all atoms in the cycle are aromatic, 0 otherwise.
      has_heteroatom: 1 if the cycle contains a heteroatom (i.e., an atom that is not C or H), 0 otherwise.
      is_saturated: 1 if all atoms in the cycle are sp3 hybridized, 0 otherwise.

    Additionally, each atom as a node in the cell complex is equipped with its position (if use_position==True)
     according to RDKit ("pos" attribute) and with its atomic number ("atomic_number" attribute).

    Extra information is added to each cell. In particular, the following features are added:
    - smiles: smiles input string representing the molecule.
    - mol: RDKit molecule object obtained by Chem.MolFromSmiles from the input smiles.
    Args:
        smiles (str): A SMILES string.
        use_positions (bool): If True, the positions of the atoms are used as node features.
        atoms_in_dataset (list[str]): List of atoms in the dataset in periodic table notation. Usually, molecule
         datasets use a subset of atoms in the periodic table. The order of the atoms in the list is the order used to
          assign the one-hot encoding to the atom type.
        bonds_in_dataset (list[BondType]): List of bond types in the dataset. The order of the bonds in the list is the
            order used to assign the one-hot encoding to the bond type.
    Returns:
        CellComplex: A cellular_data complex.
    """
    # Preprocess important data to assign features to the molecular graph
    atom_types = {elem: num for num, elem in enumerate(atoms_in_dataset)}
    bonds = {elem: num for num, elem in enumerate(bonds_in_dataset)}
    chirality_types = {
        ChiralType.CHI_UNSPECIFIED: 0,
        ChiralType.CHI_TETRAHEDRAL_CW: 1,
        ChiralType.CHI_TETRAHEDRAL_CCW: 2,
        ChiralType.CHI_OTHER: 3,
    }

    # rdkit version 2024.3.5 returns 8 stereos
    bond_stereo_types = {
        stereo: torch.tensor([idx]) for idx, stereo in BS.values.items()
    }
    # bond directions
    bond_direction_types = {
        direction: torch.tensor([idx]) for idx, direction in BD.values.items()
    }
    # Get molecule from smiles.
    mol, conf = get_molecule_and_conformer(smiles)
    N = mol.GetNumAtoms()
    if use_positions:
        pos = conf.GetPositions()
        pos = torch.tensor(pos, dtype=torch.float)
    type_idx = []
    atomic_number = []
    aromatic = []
    sp = []
    sp2 = []
    sp3 = []
    chiralities = []
    total_degrees = []
    formal_charges = []
    num_radical_electrons = []

    for atom in mol.GetAtoms():
        type_idx.append(atom_types[atom.GetSymbol()])
        atomic_number.append(atom.GetAtomicNum())
        aromatic.append(1 if atom.GetIsAromatic() else 0)
        hybridization = atom.GetHybridization()
        sp.append(1 if hybridization == HybridizationType.SP else 0)
        sp2.append(1 if hybridization == HybridizationType.SP2 else 0)
        sp3.append(1 if hybridization == HybridizationType.SP3 else 0)
        chiralities.append(chirality_types[atom.GetChiralTag()])
        total_degrees.append(atom.GetTotalDegree())
        formal_charges.append(atom.GetFormalCharge())
        num_radical_electrons.append(atom.GetNumRadicalElectrons())

    z = torch.tensor(atomic_number, dtype=torch.long)  # Atomic numbers of the molecule.
    rows, cols = [], []
    edge_types, bond_stereos, bond_dirs, other_bonds_features = [], [], [], []
    for bond in mol.GetBonds():
        other_bond_feat = []
        start, end = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        rows += [start, end]
        cols += [end, start]
        edge_types += 2 * [bonds[bond.GetBondType()]]
        # Get the conjugation status of the bond
        is_conjugated = int(bond.GetIsConjugated())  # float
        other_bond_feat.append(is_conjugated)
        # Get the ring status of the bond
        is_in_ring = int(bond.IsInRing())  # float
        other_bond_feat.append(is_in_ring)
        # Get the bond stereochemistry and encode it as a one-hot tensor
        bond_stereo = int(bond_stereo_types[bond.GetStereo()])
        bond_stereos += 2 * [bond_stereo]
        # Get the bond direction and encode it as a one-hot tensor
        bond_dir = int(bond_direction_types[bond.GetBondDir()])
        bond_dirs += 2 * [bond_dir]
        # Add other features.
        other_bonds_features += 2 * [other_bond_feat]
    edge_index = torch.tensor([rows, cols], dtype=torch.long)
    edge_type = torch.tensor(edge_types, dtype=torch.long)
    bond_stereo = torch.tensor(bond_stereos, dtype=torch.long)
    bond_dir = torch.tensor(bond_dirs, dtype=torch.long)
    other_bonds_features = torch.tensor(other_bonds_features, dtype=torch.long)
    edge_type = one_hot(edge_type, num_classes=len(bonds), dtype=torch.long)
    bond_stereo = one_hot(
        bond_stereo, num_classes=len(bond_stereo_types), dtype=torch.long
    )
    bond_dir = one_hot(
        bond_dir, num_classes=len(bond_direction_types), dtype=torch.long
    )
    edge_attr = torch.cat(
        [edge_type, bond_stereo, bond_dir, other_bonds_features], dim=1
    )
    perm = (edge_index[0] * N + edge_index[1]).argsort()
    edge_index = edge_index[:, perm]
    edge_attr = edge_attr[perm]
    row, col = edge_index
    hs = (z == 1).to(torch.float)
    num_hs = scatter(hs[row], col, dim_size=N, reduce="sum").tolist()
    x1 = one_hot(torch.tensor(type_idx), num_classes=len(atom_types))
    x2 = (
        torch.tensor([atomic_number, aromatic, sp, sp2, sp3, num_hs], dtype=torch.float)
        .t()
        .contiguous()
    )
    x3 = one_hot(torch.tensor(chiralities), num_classes=len(chirality_types))
    x4 = (
        torch.tensor(
            [total_degrees, formal_charges, num_radical_electrons], dtype=torch.float
        )
        .t()
        .contiguous()
    )
    x = torch.cat([x1, x2, x3, x4], dim=-1)
    # Create cell complex and add general features of the complex
    cell_complex = CellComplex()
    cell_complex.smiles = smiles
    cell_complex.mol = mol
    # Add node and edge features to the cell complex.
    # Iterate through all the nodes and their features and add them to the cellular complex
    for i in range(N):
        if use_positions:
            cell_complex.add_node(i, x=x[i], pos=pos[i], atomic_number=z[i])
        else:
            cell_complex.add_node(i, x=x[i], atomic_number=z[i])
    # Iterate through all the edges and their features and add them to the cellular complex
    for i in range(edge_index.size(1)):
        cell_complex.add_edge(
            int(edge_index[0, i]), int(edge_index[1, i]), x=edge_attr[i]
        )
    # Now, we create the rings (minimal rings) and we add the corresponding features.
    cells = set()
    ring_info = mol.GetRingInfo()
    for ring in ring_info.AtomRings():
        feature_vector = compute_ring_features(frozenset(ring), mol)
        cells.add((tuple(ring), feature_vector))
    # Remove rings with less than 3 atoms
    cells = {cell for cell in cells if len(cell[0]) >= 3}

    # Filter out rings that contain simpler rings within themselves
    filtered_cells = {
        cell
        for cell in cells
        if not any(
            frozenset(cell[0]) > frozenset(other_cell[0])
            for other_cell in cells
            if cell != other_cell
        )
    }
    # Add cells to the simplicial complex
    for cell in filtered_cells:
        cell_complex.add_cell(cell=cell[0], rank=2, x=cell[1])
    assert cell_complex.shape[0] == N and cell_complex.shape[1] == mol.GetNumBonds()
    return cell_complex


def extract_molecule_signals(
    cell_complex: CellComplex,
) -> dict[int, Float[torch.Tensor, "..."]]:
    signals = dict()
    for dim in range(cell_complex.dim + 1):
        concatenated_features = []
        for cell in cell_complex.skeleton(dim):
            concatenated_features.append(cell_complex[cell]["x"])
        signals[dim] = torch.stack(concatenated_features).to(torch.float32)
    return signals
