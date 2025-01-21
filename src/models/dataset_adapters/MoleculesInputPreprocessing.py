import torch
from torch import nn
from torch.nn import Module

from datasets.DataTypes import CellComplexData


def categories_to_integers(categories):
    """
    Given a list of categories, returns a dictionary that maps each category to an integer
    """
    return {category: i for i, category in enumerate(categories)}


# Atom features

atom_features = ['atomic_number', 'total_valence', 'degree', 'implicit_valence', 'aromaticity_node', 'chiral_tag',
                 'formal_charge', 'hybridization']

atom_feature_type = {'atomic_number': 'categorical', 'total_valence': 'numerical', 'degree': 'numerical',
                     'implicit_valence': 'numerical', 'aromaticity_node': 'bool', 'chiral_tag': 'categorical',
                     'formal_charge': 'numerical', 'hybridization': 'categorical'}
# size of atom features: emb_dim*4 + 4

# HACK
# atomic_number = categories_to_integers([1, 6, 7, 8, 9, 14, 15, 16, 17, 19, 20, 26, 29, 30, 35, 53])
atomic_number = categories_to_integers(list(range(1, 129)))
aromaticity_node = categories_to_integers([0, 1])
chiral_tag = {-1: 0, 0: 0, 1: 1, 2: 2}
hybridization = {0: 0, 1: 1, 2: 2, 3: 3, 4: 4, 5: 5, 6: 6, 7: 7, 8: 8}

# Bond features

bond_features = ['bond_type', 'conjugation', 'ring_membership', 'stereo', 'rotatability', 'smallest_ring_size',
                 'electronegativity_difference']
bond_feature_type = {'bond_type': 'categorical', 'conjugation': 'bool', 'ring_membership': 'bool',
                     'stereo': 'categorical',
                     'rotatability': 'bool', 'smallest_ring_size': 'numerical',
                     'electronegativity_difference': 'numerical'}

# size of bond features: emb_dim*5 + 2

bond_type = {0: 0, 1: 1, 2: 2, 3: 3, 4: 4}
conjugation = categories_to_integers([0, 1])
ring_membership = categories_to_integers([0, 1])
stereo = categories_to_integers([0, 1, 2, 3, 4, 5, 6, 7])
rotability = categories_to_integers([0, 1])

# Ring features

ring_features = ['size', 'aromaticity_ring', 'heteroatom_count', 'saturation', 'fusion', 'average_electronegativity']
ring_feature_type = {'size': 'numerical', 'aromaticity_ring': 'bool', 'heteroatom_count': 'numerical',
                     'saturation': 'bool', 'fusion': 'bool', 'average_electronegativity': 'numerical'}

# size of ring features: emb_dim*3 + 3

aromaticity_ring = categories_to_integers([0, 1])
saturation = categories_to_integers([0, 1])
fusion = categories_to_integers([0, 1])

# Categorical feature selection map
categorical_features = {'atomic_number': atomic_number, 'aromaticity_node': aromaticity_node, 'chiral_tag': chiral_tag,
                        'hybridization': hybridization, 'bond_type': bond_type, 'conjugation': conjugation,
                        'ring_membership': ring_membership, 'stereo': stereo, 'rotatability': rotability,
                        'aromaticity_ring': aromaticity_ring, 'saturation': saturation,
                        'fusion': fusion}

has_padding_idx = {'atomic_number': False, 'aromaticity_node': False, 'chiral_tag': True, 'hybridization': True,
                   'bond_type': True, 'conjugation': False, 'ring_membership': False, 'stereo': False,
                   'rotatability': False, 'hydrogen_bond': False, 'aromaticity_ring': False, 'saturation': False,
                   'fusion': False}


def map_category_to_index(tensor, mapping_dict):
    # Create a new tensor with the same shape as the input
    result = torch.empty_like(tensor, dtype=torch.long)

    # Iterate through unique values in the tensor
    for value in tensor.unique():
        # Get the mapped value from the dictionary
        mapped_value = mapping_dict.get(value.item(), -1)  # -1 as default if key not found
        if mapped_value == -1:
            raise ValueError(f"Value {value.item()} not found in the mapping dictionary.")
        # Create a mask for this value
        mask = tensor == value

        # Apply the mapped value to all matching positions
        result[mask] = mapped_value

    return result


class FeatureEncoder(Module):
    def __init__(self, emb_dim, features, feature_types):
        super().__init__()
        self.features = features
        self.emb_dim = emb_dim
        self.feature_types = feature_types
        self.embedding_layers = torch.nn.ModuleDict()
        for idx_feature, feature in enumerate(self.features):
            feature_type = self.feature_types[feature]
            if feature_type in {'categorical', 'bool'}:
                emb = torch.nn.Embedding(len(categorical_features[feature]), self.emb_dim,
                                         padding_idx=(0 if has_padding_idx[feature] else None))
                torch.nn.init.xavier_uniform_(emb.weight.data)
                self.embedding_layers[feature] = emb

    def forward(self, x):
        x_processed = []
        for i, feature in enumerate(self.features):
            feature_type = self.feature_types[feature]
            if feature_type in {'categorical', 'bool'}:
                with torch.no_grad():
                    x_i = map_category_to_index(x[:, i], categorical_features[feature])
                x_feat_processed = self.embedding_layers[feature](x_i)
            else:
                x_feat_processed = x[:, i].float()
                x_feat_processed = x_feat_processed.unsqueeze(1)
            x_processed.append(x_feat_processed)
        return torch.cat(x_processed, dim=1)

    def compute_final_dimension(self):
        embeddable_features = [feature for feature in self.features
                               if self.feature_types[feature] in {'categorical', 'bool'}]
        return len(embeddable_features) * self.emb_dim + len(self.features) - len(embeddable_features)


class AtomEncoder(FeatureEncoder):

    def __init__(self, emb_dim):
        super().__init__(emb_dim, atom_features, atom_feature_type)


class BondEncoder(FeatureEncoder):
    def __init__(self, emb_dim):
        super().__init__(emb_dim, bond_features, bond_feature_type)


class RingEncoder(FeatureEncoder):
    def __init__(self, emb_dim):
        super().__init__(emb_dim, ring_features, ring_feature_type)


class MoleculeEncoder(nn.Module):
    def __init__(self, embedding_dim: int = 8):
        super().__init__()
        self.atom_encoder = AtomEncoder(embedding_dim)
        self.bond_encoder = BondEncoder(embedding_dim)
        self.ring_encoder = RingEncoder(embedding_dim)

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
