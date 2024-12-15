import torch
from torch import nn

from datasets.DataTypes import CellComplexData
from datasets.molecules.Molhiv import Molhiv
from datasets.molecules.ZINC import ZINC


class AtomEncoder(nn.Module):
    # Final size is 2*embedding_dim +9
    # For true/false values, we use only one embedding dimension.
    def __init__(self, number_of_atoms_considered: int, embedding_dim: int):
        super().__init__()
        self.number_of_atoms_considered = number_of_atoms_considered
        self.type_atom_emb = nn.Embedding(self.number_of_atoms_considered, embedding_dim)
        self.aromatic_emb = nn.Embedding(2, 1)
        self.sp_emb = nn.Embedding(2, 1)
        self.sp2_emb = nn.Embedding(2, 1)
        self.sp3_emb = nn.Embedding(2, 1)
        self.chirality_emb = nn.Embedding(4, embedding_dim)
        self.categorical_indices_to_embedding_fns = {
            0: self.type_atom_emb,
            2: self.aromatic_emb,
            3: self.sp_emb,
            4: self.sp2_emb,
            5: self.sp3_emb,
            7: self.chirality_emb,
        }
        self.non_categorical_indices = [1, 6, 8, 9, 10]

    def forward(self, x_atoms: torch.Tensor):
        # See Smiles2Cell.py for more information.
        encoded_features = None
        for idx, emb_fn in self.categorical_indices_to_embedding_fns.items():
            if encoded_features is None:
                encoded_features = emb_fn(x_atoms[:, idx].long())
            else:
                encoded_features = torch.cat([encoded_features, emb_fn(x_atoms[:, idx].long())], dim=1)
        for idx in self.non_categorical_indices:
            encoded_features = torch.cat([encoded_features, x_atoms[:, idx].unsqueeze(-1)], dim=1)
        return encoded_features


class BondEncoder(nn.Module):
    # For true/false values, we use only one embedding dimension.
    # Final size is embedding_dim*3 + 2
    def __init__(self, number_of_bonds_considered: int, embedding_dim: int):
        super().__init__()
        self.number_of_bonds_considered = number_of_bonds_considered
        self.type_bond_emb = nn.Embedding(self.number_of_bonds_considered, embedding_dim)
        self.stereo_bond_emb = nn.Embedding(8, embedding_dim)
        self.bond_direction_emb = nn.Embedding(7, embedding_dim)
        self.is_conjugated_emb = nn.Embedding(2, 1)
        self.is_in_ring_emb = nn.Embedding(2, 1)
        self.categorical_indices_to_embedding_fns = {
            0: self.type_bond_emb,
            1: self.stereo_bond_emb,
            2: self.bond_direction_emb,
            3: self.is_conjugated_emb,
            4: self.is_in_ring_emb,
        }

    def forward(self, x_bonds: torch.Tensor):
        # See Smiles2Cell.py for more information.
        encoded_features = None
        for idx, emb_fn in self.categorical_indices_to_embedding_fns.items():
            if encoded_features is None:
                encoded_features = emb_fn(x_bonds[:, idx].long())
            else:
                encoded_features = torch.cat([encoded_features, emb_fn(x_bonds[:, idx].long())], dim=1)
        return encoded_features


class RingEncoder(nn.Module):
    # For true/false values, we use only one embedding dimension.
    # Final size is 4
    def __init__(self):
        super().__init__()
        self.is_aromatic_emb = nn.Embedding(2, 1)
        self.has_heteroatom_emb = nn.Embedding(2, 1)
        self.is_saturated_emb = nn.Embedding(2, 1)
        self.categorical_indices_to_embedding_fns = {
            1: self.is_aromatic_emb,
            2: self.has_heteroatom_emb,
            3: self.is_saturated_emb,
        }
        self.non_categorical_indices = [0]

    def forward(self, x_rings: torch.Tensor):
        encoded_features = None
        for idx, emb_fn in self.categorical_indices_to_embedding_fns.items():
            if encoded_features is None:
                encoded_features = emb_fn(x_rings[:, idx].long())
            else:
                encoded_features = torch.cat([encoded_features, emb_fn(x_rings[:, idx].long())], dim=1)
        for idx in self.non_categorical_indices:
            encoded_features = torch.cat([encoded_features, x_rings[:, idx].unsqueeze(-1)], dim=1)
        return encoded_features


class MoleculeEncoder(nn.Module):
    def __init__(self, number_of_atoms_considered: int, number_of_bonds_considered: int, embedding_dim: int = 8):
        super().__init__()
        self.atom_encoder = AtomEncoder(number_of_atoms_considered, embedding_dim)
        self.bond_encoder = BondEncoder(number_of_bonds_considered, embedding_dim)
        self.ring_encoder = RingEncoder()

    def forward(self, x: CellComplexData):
        signals_processed = {}
        atoms = self.atom_encoder(x.signals[0])
        signals_processed[0] = atoms
        if 1 in x.signals:
            bonds = self.bond_encoder(x.signals[1])
            signals_processed[1] = bonds
        if 2 in x.signals:
            rings = self.ring_encoder(x.signals[2])
            signals_processed[2] = rings
        x.signals = signals_processed
        return x


class MolhivInputPreprocessing(nn.Module):
    def __init__(self, embedding_dim: int = 8):
        super().__init__()
        self.molecule_encoder = MoleculeEncoder(len(Molhiv.atoms_in_dataset),
                                                len(Molhiv.bond_types_in_dataset),
                                                embedding_dim)

    def forward(self, x: CellComplexData):
        return self.molecule_encoder(x)


class ZincInputPreprocessing(nn.Module):
    def __init__(self, embedding_dim: int = 8):
        super().__init__()
        self.molecule_encoder = MoleculeEncoder(len(ZINC.atoms_in_dataset),
                                                len(ZINC.bond_types_in_dataset),
                                                embedding_dim)
