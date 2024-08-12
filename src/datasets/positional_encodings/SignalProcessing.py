import numpy as np
from toponetx.classes import CellComplex, SimplicialComplex

from datasets.positional_encodings.Hodgelets import get_hodgelets
from datasets.positional_encodings.TopologicalSlepians import get_topological_slepians


def pad_atoms_if_needed(atoms, length_pos_enc, padding):
    if not padding and atoms.shape[1] < length_pos_enc:
        raise ValueError(
            f"If padding is not used, the number or atoms in the dictionary of topological slepians"
            f"must be greater or equal to the length of the positional encoding. ç"
            f"Got {length_pos_enc} and {atoms.shape[1]}."
        )
    if length_pos_enc > atoms.shape[1]:
        atoms = np.pad(
            atoms,
            ((0, 0), (0, length_pos_enc - atoms.shape[1])),
            "constant",
            constant_values=(0, 0),
        )
    return atoms[:, :length_pos_enc]


def topological_slepians_positional_encoding(
        t_complex: CellComplex | SimplicialComplex,
        dim_positional_encodings: int,
        length_pos_enc: int,
        padding=True,
):
    if isinstance(t_complex, SimplicialComplex):
        raise NotImplementedError("SimplicialComplex not supported yet.")
    slepians = get_topological_slepians(t_complex, dim_positional_encodings)
    return pad_atoms_if_needed(slepians, length_pos_enc, padding)


def hodgelets_positional_encoding(
        t_complex: CellComplex | SimplicialComplex,
        dim_positional_encodings: int,
        length_pos_enc: int,
        padding=True,
):
    if isinstance(t_complex, SimplicialComplex):
        raise NotImplementedError("SimplicialComplex not supported yet.")
    if t_complex.dim == 0 and dim_positional_encodings == 0:
        return np.zeros(shape=(t_complex.shape[0], length_pos_enc))
    hodgelets = get_hodgelets(t_complex, dim_positional_encodings)
    return pad_atoms_if_needed(hodgelets, length_pos_enc, padding)
