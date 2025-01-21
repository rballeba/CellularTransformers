from typing import Any, Dict, List, Tuple

import matplotlib.pyplot as plt
import networkx as nx
import torch
from jaxtyping import Float
from mendeleev import element
from rdkit import Chem
from rdkit.Chem import AllChem, rdchem
from rdkit.Chem import rdMolTransforms as rdmt
from toponetx import CellComplex

def mol2cell_length(
) -> dict[int, int]:
    return {
        0: 8,  # Atom features
        1: 8,  # Bond features
        2: 6,  # Cell features
    }


class MolecularGraph:
    """
    A representation of a molecule as a graph.

    Attributes:
        molecule (rdkit.Chem.rdchem.Mol): An RDKit molecule object with hydrogens and 3D structure.

    Args:
        smiles (str): A SMILES representation of the molecule.
        n_conformers (int): Number of conformations to generate for this compound. The first one is the most stable
            conformation.

    Example:
        smiles = "O=C(C)Oc1ccccc1C(=O)O"
        graph = MolecularGraph(smiles)
    """

    def __init__(self, smiles: str, n_conformers: int = 50) -> None:
        self.molecule = Chem.MolFromSmiles(smiles)
        self.molecule = Chem.AddHs(self.molecule)  # Add hydrogens to generate a proper 3D structure
        self.n_conformers = n_conformers
        self._generate_most_stable_conformer()  # Generate the most stable conformer for the molecule
        self.molecule_to_graph()

    def _generate_most_stable_conformer(self, verbose: bool = False) -> None:
        """
        Generates and sets the most stable conformer for the molecule.

        This method creates multiple 3D conformers for the given molecule using the ETKDG (Experimental Torsion
        Knowledge Distance Geometry) method and minimizes their energies using the UFF (Universal Force Field).
        After energy  minimization, the method identifies the conformer with the lowest energy (most
        thermodynamically stable) and sets it as the active conformer for the molecule.
        """
        # Generate multiple conformers using ETKDG
        AllChem.EmbedMultipleConfs(self.molecule, numConfs=self.n_conformers, params=AllChem.ETKDG())

        # Retrieve conformer IDs
        self.conf_ids = [conf.GetId() for conf in self.molecule.GetConformers()]

        # Minimize all conformers and rank them by their energy
        conformer_energies = []
        for conf_id in self.conf_ids:
            ff = AllChem.UFFGetMoleculeForceField(self.molecule, confId=conf_id)
            ff.Minimize()  # Minimize the conformer
            energy = ff.CalcEnergy()  # Calculate its energy
            conformer_energies.append((conf_id, energy))

        # Sort by energy. First will be the most stable (lowest energy)
        sorted_conformers = sorted(conformer_energies, key=lambda x: x[1])
        if verbose is True:
            print("Sorted conformers (conformer id, conformer energy):\n", sorted_conformers)
            print(100 * "#")

        # Store the ID of the most stable conformer
        self.most_stable_conformer_id = sorted_conformers[0][0]

        # Store the most stable conformer itself
        self.conformer = self.molecule.GetConformer(self.most_stable_conformer_id)

    @staticmethod
    def get_atom_features(atom: Chem.Atom) -> torch.Tensor:
        """
        Extract a feature vector for a given atom.

        Args:
            atom (rdkit.Chem.rdchem.Atom): An RDKit atom object.

        Returns:
            torch.Tensor: A tensor representing the feature vector of the atom, which includes:
                - Atomic Number: The atomic number of the atom.
                - Total Valence: The total number of bonds to an atom.
                - Degree: The degree of the atom, i.e., the number of neighbors it has.
                - Implicit Valence: The number of implicit hydrogens the atom has.
                - Aromaticity: A binary flag indicating whether the atom is part of an aromatic ring (1 if True, else 0)
                - Chiral Tag: An integer representation of the atom's chirality.
                - Formal Charge (offset): The formal charge of the atom offset by a constant value (e.g., +3).
                - Hybridization: An integer representation of the atom's hybridization state (e.g., sp2, sp3).
        """
        CHIRAL_TAG = {
            Chem.ChiralType.CHI_UNSPECIFIED: 0,
            Chem.ChiralType.CHI_TETRAHEDRAL_CW: 1,  # R configuration (clockwise)
            Chem.ChiralType.CHI_TETRAHEDRAL_CCW: 2,
        }  # S configuration (counter-clockwise)
        CHARGE_OFFSET = 3  # Assuming the minimum charge in the dataset is -3, avoid a negative input
        return torch.tensor(
            [
                atom.GetAtomicNum(),
                atom.GetTotalValence(),
                atom.GetDegree(),
                atom.GetImplicitValence(),
                int(atom.GetIsAromatic()),
                CHIRAL_TAG.get(atom.GetChiralTag(), -1),
                atom.GetFormalCharge() + CHARGE_OFFSET,  # offsetting the formal charge
                int(atom.GetHybridization()),  # Casting enumeration to integer
            ]
        )

    def get_bond_features(self, bond: Chem.Bond) -> torch.Tensor:
        """
        Extract a feature vector for a given bond.

        Args:
            bond (rdkit.Chem.rdchem.Bond): An RDKit bond object.

        Returns:
            torch.Tensor: A tensor representing the feature vector of the bond, which includes:
                - Bond Type: An integer representation of the bond type (single, double, triple, or aromatic).
                - Conjugation: A binary flag indicating whether the bond is conjugated (1 if True, 0 otherwise).
                - Ring Membership: A binary flag indicating whether the bond is part of a ring (1 if True, 0 otherwise).
                - Stereo Configuration: An integer representation of the bond's stereo configuration. The possible
                    values for double bond stereochemistry are from the rdkit.Chem.rdchem.BondStereo enumeration:
                    STEREONONE: No stereochemistry. STEREOANY: Unspecified stereochemistry (any).
                    STEREOZ: The "Z" configuration (cis). STEREOE: The "E" configuration (trans).
                    While single and triple bonds don't exhibit cis/trans or E/Z stereochemistry like double bonds,
                    they can be involved in other types of stereochemical phenomena.
                - Rotatability: A binary flag indicating whether the bond is rotatable (1 if rotatable, 0 otherwise).
                - Smallest Ring Size: The smallest ring size that the bond is a part of, or 0 if not in any ring.
                - Electronegativity Difference: The difference in electronegativity between the two atoms of the bond,
                indicating bond polarity.
                - Hydrogen Bond Flag: A binary flag indicating whether the bond is a hydrogen bond (1 if True, 0
                otherwise).
        """
        begin_atom = bond.GetBeginAtom()
        end_atom = bond.GetEndAtom()

        # Get bond type (single, double, triple or aromatic)
        bond_type = self.get_bond_type(bond)

        # Check if bond is rotatable
        is_rotatable = self.is_rotatable_bond(bond)

        # Get the smallest the ring size if a bond is part of ring
        smallest_ring_size = self.get_smallest_ring_size_of_bond(bond)

        # Electronegativity difference (to compute bond polarity)
        electronegativity_diff = self.get_bond_polarity(begin_atom, end_atom)

        # Check if the bond is a Hydrogen bond (approximated)
        is_h_bond = self.is_hydrogen_bond(begin_atom, end_atom)

        return torch.tensor(
            [
                bond_type,
                int(bond.GetIsConjugated()),
                int(bond.IsInRing()),
                int(bond.GetStereo()),  # Casting enumeration to integer
                is_rotatable,
                smallest_ring_size,
                electronegativity_diff,
                is_h_bond,
            ]
        )

    def get_ring_features(self, ring: List[int]) -> torch.Tensor:
        """
        Extract a feature vector for a given ring.

        Args:
            ring (list[int]): A list of atom indices representing a ring in the molecule.

        Returns:
            torch.Tensor: A tensor representing the feature vector of the ring, which includes:
                - Ring Size: Number of atoms in the ring.
                - Is Aromatic: A binary flag indicating whether the ring is aromatic (1 if True, 0 otherwise).
                - Heteroatom Count: The number of non-carbon atoms in the ring.
                - Is Saturated: A binary flag indicating whether the ring is saturated (only single bonds, 1 if True, 0 otherwise).
                - Has Fusion: A binary flag indicating if the ring shares any atom with another ring (1 if True, 0 otherwise).
                - Average Electronegativity: Average electronegativity of atoms in the ring.
        """
        # Determine if ring is aromatic
        is_aromatic = int(self.molecule.GetAtomWithIdx(ring[0]).GetIsAromatic())

        # Count heteroatoms in the ring
        heteroatom_count = sum(1 for idx in ring if self.molecule.GetAtomWithIdx(idx).GetSymbol() != "C")

        # Check if ring is saturated
        is_saturated = int(
            all(
                [
                    self.molecule.GetBondBetweenAtoms(ring[i], ring[(i + 1) % len(ring)]).GetBondType()
                    == Chem.BondType.SINGLE
                    for i in range(len(ring))
                ]
            )
        )

        # Check if the ring shares any atom with another ring (fusion)
        has_fusion = int(any(self.molecule.GetRingInfo().NumAtomRings(idx) > 1 for idx in ring))

        # Calculate average electronegativity of the ring
        avg_electronegativity = sum(
            [element(self.molecule.GetAtomWithIdx(idx).GetSymbol()).electronegativity(scale="pauling") for idx in ring]
        ) / len(ring)

        return torch.tensor([len(ring), is_aromatic, heteroatom_count, is_saturated, has_fusion, avg_electronegativity])

    @staticmethod
    def get_bond_type(bond: Chem.Bond) -> int:
        """
        Retrieve the type of a chemical bond as an integer.
        This method maps the bond type to an integer based on the following:
        - Single bond: 1
        - Double bond: 2
        - Triple bond: 3
        - Aromatic bond: 4
        If the bond type does not match any of the above, 0 is returned.

        Args:
            bond (rdkit.Chem.rdchem.Bond): The bond whose type is to be determined.

        Returns:
            int: An integer representing the bond type, where:
                 1 corresponds to a single bond,
                 2 corresponds to a double bond,
                 3 corresponds to a triple bond,
                 4 corresponds to an aromatic bond, and
                 0 corresponds to any other bond type or an undefined bond type.
        """
        bond_type_mapping = {
            Chem.BondType.SINGLE: 1,
            Chem.BondType.DOUBLE: 2,
            Chem.BondType.TRIPLE: 3,
            Chem.BondType.AROMATIC: 4,
        }
        return bond_type_mapping.get(bond.GetBondType(), 0)

    def is_rotatable_bond(self, bond: rdchem.Bond) -> int:
        """
        Determine if a given bond is rotatable.
        A bond is considered rotatable if it meets the following criteria:
        - It is a single bond.
        - It is not part of a ring.
        - Neither atom involved in the bond is a hydrogen atom.
        - The bond is not terminal (i.e., neither atom is bonded to only one other atom).
        - The bond is not an amide bond (i.e., does not have a CONH arrangement).

        Args:
            bond (rdkit.Chem.rdchem.Bond): An RDKit bond object.

        Returns:
            int: 1 if the bond is rotatable, otherwise 0.
        """
        # Exclude bonds that aren't single bonds
        if bond.GetBondType() != Chem.BondType.SINGLE:
            return 0

        # Exclude bonds in a ring
        if bond.IsInRing():
            return 0

        begin_atom = bond.GetBeginAtom()
        end_atom = bond.GetEndAtom()

        # Exclude bonds with Hydrogen
        if begin_atom.GetSymbol() == "H" or end_atom.GetSymbol() == "H":
            return 0

        # Exclude terminal bonds
        if begin_atom.GetDegree() == 1 or end_atom.GetDegree() == 1:
            return 0

        # Exclude amide bonds (CONH), check specifically for the CONH arrangement
        def has_carbonyl_oxygen(atom, mol):
            """Check if the given atom has a neighboring carbonyl oxygen."""
            for neighbor in atom.GetNeighbors():
                # Check only the neighbors that are oxygen
                if neighbor.GetSymbol() == "O":
                    # Get the bond between the current atom and the oxygen atom
                    o_bond = mol.GetBondBetweenAtoms(atom.GetIdx(), neighbor.GetIdx())
                    # Check if the bond is a double bond, indicating a carbonyl group
                    if o_bond.GetBondType() == Chem.rdchem.BondType.DOUBLE:
                        return True
            return False

        if (
            begin_atom.GetSymbol() == "C"
            and end_atom.GetSymbol() == "N"
            and has_carbonyl_oxygen(begin_atom, self.molecule)
        ) or (
            begin_atom.GetSymbol() == "N"
            and end_atom.GetSymbol() == "C"
            and has_carbonyl_oxygen(end_atom, self.molecule)
        ):
            return 0

        return 1

    def get_smallest_ring_size_of_bond(self, bond: rdchem.Bond) -> int:
        """
        Return the smallest ring size that a bond is part of.

        Args:
            bond (rdkit.Chem.rdchem.Bond): An RDKit bond object.

        Returns:
            int: The smallest ring size if the bond is part of any ring, otherwise 0.

        Note:
            In drug design, small ring systems often form the basis of key pharmacophoric elements.
            The presence or absence of these small rings can significantly influence how a molecule interacts with
            biological targets, such as enzymes and receptors.
            Additionally, bonds in smaller rings play a more crucial role in the chemical reactivity and stability of
            a molecule. In larger rings, atoms have more flexibility and can adopt conformations that minimize angle
            and torsional strain, making them less reactive due to ring size alone.
        """
        ring_info = self.molecule.GetRingInfo()
        bond_rings = [ring for ring in ring_info.BondRings() if bond.GetIdx() in ring]

        if bond_rings:
            return min(map(len, bond_rings))
        else:
            return 0

    @staticmethod
    def get_bond_polarity(begin_atom: rdchem.Atom, end_atom: rdchem.Atom) -> float:
        """
        Compute the polarity of a bond based on the electronegativity of its atoms.
        This function calculates the bond polarity by determining the absolute difference
        in the Pauling scale electronegativities of the two atoms constituting the bond.

        Args:
            begin_atom (rdkit.Chem.rdchem.Atom): The beginning atom of the bond.
            end_atom (rdkit.Chem.rdchem.Atom): The ending atom of the bond.

        Returns:
            float: The bond polarity based on electronegativity difference.
        """
        chi_begin = element(begin_atom.GetSymbol()).electronegativity(scale="pauling")
        chi_end = element(end_atom.GetSymbol()).electronegativity(scale="pauling")
        return abs(chi_begin - chi_end)

    def is_hydrogen_bond(self, begin_atom: rdchem.Atom, end_atom: rdchem.Atom) -> int:
        """
        Determine if a bond can be classified as a hydrogen bond based on certain criteria.
        This function checks the distance and angle criteria for a hydrogen bond:
        1. The distance between the acceptor atom and the hydrogen should be within 1.5 to 2.5 Angstroms.
        2. The angle between the donor, hydrogen, and acceptor should be between 160 and 180 degrees.

        Args:
            begin_atom (rdkit.Chem.rdchem.Atom): The first atom in the bond.
            end_atom (rdkit.Chem.rdchem.Atom): The second atom in the bond.

        Returns:
            int: 1 if the bond meets the criteria for a hydrogen bond, otherwise 0.
        """
        # Check if one of the atoms is a hydrogen and the other is a potential acceptor.
        if begin_atom.GetSymbol() == "H" and end_atom.GetSymbol() in {"O", "N", "F"}:
            hydrogen = begin_atom
            potential_acceptor = end_atom
        elif end_atom.GetSymbol() == "H" and begin_atom.GetSymbol() in {"O", "N", "F"}:
            hydrogen = end_atom
            potential_acceptor = begin_atom
        else:
            return 0

        # Identify the donor atom (the atom bonded to the hydrogen)
        donor = hydrogen.GetBonds()[0].GetOtherAtom(hydrogen)

        # The donor atom should be one of O, N, or F
        if donor.GetSymbol() not in {"O", "N", "F"}:
            return 0

        # Ensure that the potential acceptor isn't the donor itself.
        if donor.GetIdx() == potential_acceptor.GetIdx():
            return 0

        # Get the distance between the hydrogen and the potential acceptor
        distance = rdmt.GetBondLength(self.conformer, hydrogen.GetIdx(), potential_acceptor.GetIdx())
        # Criteria: Distance should be within a typical hydrogen bond range
        if 1.5 < distance < 2.5:
            # Get the angle between the donor, hydrogen, and potential acceptor
            angle = rdmt.GetAngleDeg(self.conformer, donor.GetIdx(), hydrogen.GetIdx(), potential_acceptor.GetIdx())
            # Criteria: Angle should be close to linear
            if 160 <= angle <= 180:
                return 1

        return 0

    def get_atom_positions_most_stable_conformer(self, atom_idx: int) -> torch.Tensor:
        """
        Fetch the 3D position of an atom from its most stable conformer.

        Args:
            atom_idx (int): Index of the atom whose position is to be fetched.

        Returns:
            torch.Tensor: A tensor representing the 3D coordinates of the atom.
        """
        pos = self.conformer.GetAtomPosition(atom_idx)
        return torch.tensor([pos.x, pos.y, pos.z])

    def molecule_to_graph(self) -> None:
        """
        Convert the molecule to a graph representation.

        This function constructs the graph representation of a molecule, extracting node indices, node positions,
        node features, edge indices, edge features, ring indices, and ring features. The extracted information is then
        returned as a tuple.

        Attributes Set:
            - self.node_indices (List[int]): The indices of the atoms in the molecule.
            - self.node_positions (Dict[int, Any]): A dictionary mapping each atom index to its position.
            - self.node_features (Dict[int, Any]): A dictionary mapping each atom index to its associated features.
            - self.edge_indices (List[Tuple[int, int]]): A list of tuples where each tuple contains the indices of the start and end atoms of a bond.
            - self.edge_features (Dict[Tuple[int, int], Any]): A dictionary mapping each tuple of bond indices to the bond's features.
            - self.ring_indices (List[List[int]]): A list where each sublist contains the indices of atoms that form a ring in the molecule.
            - self.ring_features (Dict[Tuple[int, ...], Any]): A dictionary mapping each tuple of ring indices to the ring's features.
        """
        self.node_indices = [atom.GetIdx() for atom in self.molecule.GetAtoms()]
        self.node_positions = {
            atom.GetIdx(): self.get_atom_positions_most_stable_conformer(atom.GetIdx())
            for atom in self.molecule.GetAtoms()
        }
        self.node_features = {atom.GetIdx(): self.get_atom_features(atom) for atom in self.molecule.GetAtoms()}

        self.edge_indices = []
        self.edge_features = {}
        for bond in self.molecule.GetBonds():
            start, end = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
            self.edge_indices.append((start, end))
            self.edge_features[(start, end)] = self.get_bond_features(bond)

        self.ring_indices = self.molecule.GetRingInfo().AtomRings()
        self.ring_indices = [list(ring) for ring in self.ring_indices]
        self.ring_features = {}
        for ring in self.ring_indices:
            self.ring_features[tuple(ring)] = self.get_ring_features(ring)

    @staticmethod
    def visualize_molecule(
        node_indices: List[int],
        node_features: Dict[int, Any],
        edge_indices: List[Tuple[int, int]],
        node_positions: Dict[int, torch.Tensor],
    ) -> None:
        """
        Visualize the molecular graph using networkx and matplotlib.
        """
        G = nx.Graph()

        # Extracting atomic numbers to get atomic symbols
        atomic_nums = [node_features[node_idx][0].item() for node_idx in node_indices]

        # Getting atomic symbols using Chem from rdkit
        atomic_symbols = [Chem.GetPeriodicTable().GetElementSymbol(num) for num in atomic_nums]

        # Adding nodes to the graph with their indices and symbols as labels
        labels = {}
        for idx, symbol in enumerate(atomic_symbols):
            G.add_node(idx)
            labels[idx] = f"{idx} ({symbol})"

        # Adding edges
        for edge in edge_indices:
            G.add_edge(*edge)

        # Using x and y positions for 2D visualization
        pos = {idx: (node_positions[idx][1].item(), -node_positions[idx][0].item()) for idx in node_indices}

        # Drawing the graph
        nx.draw(G, pos, labels=labels, with_labels=True, node_size=700, node_color="skyblue")
        plt.show()


def mol2cell(smiles: str) -> CellComplex:
    graph = MolecularGraph(smiles)
    cc = CellComplex()

    # Adding nodes
    for n in graph.node_indices:
        cc.add_node(n)

    # Adding cells for bonds
    for r in graph.edge_indices:
        cc.add_cell(r, rank=1)

    # Adding cells for rings
    for r in graph.ring_indices:
        cc.add_cell(r, rank=2)

    # Setting cell attributes
    cc.set_cell_attributes(graph.node_features, 0, "x")
    cc.set_cell_attributes(graph.node_positions, 0, "node_position")
    cc.set_cell_attributes(graph.edge_features, 1, "x")
    cc.set_cell_attributes(graph.ring_features, 2, "x")

    return cc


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
