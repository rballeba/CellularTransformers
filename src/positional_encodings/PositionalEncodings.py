from enum import Enum

import torch
from jaxtyping import Float
from toponetx import SimplicialComplex, CellComplex

from datasets.cv.brep.CellComplexBRep import CellComplexBRep
from positional_encodings.BarycentricSubdivision import (
    BarycentricSubdivisionRandomWalkPE,
    BarycentricSubdivisionEigenvectorsPE,
)
from positional_encodings.BasePositionalEncodings import BasePositionalEncodings
from positional_encodings.HodgeLaplacianEigenvalues import HodgeLaplacianEigenvaluesPE
from positional_encodings.HodgeLaplacianEigenvectors import HodgeLaplacianEigenvectorsPE
from positional_encodings.Hodgelets import HodgeletsPE
from positional_encodings.RandomWalks import RandomWalkPE
from positional_encodings.TopologicalSlepians import TopologicalSlepiansPE
from positional_encodings.ZeroPositionalEncodings import ZeroPE


class PositionalEncodingsType(Enum):
    HODGE_LAPLACIAN_EIGENVECTORS = "HodgeLapEig"
    HODGE_LAPLACIAN_EIGENVALUES = "HodgeLapEigVal"
    ZEROS = "zeros"
    TOPOLOGICAL_SLEPIANS = "TopoSlepiansPE"
    RANDOM_WALKS = "RWPe"
    HODGELETS = "HodgeletsPE"
    BARYCENTRIC_SUBDIVISION_GRAPH_EIGENVECTORS = "BSPe"
    BARYCENTRIC_SUBDIVISION_RANDOM_WALKS_GRAPH = "RWBSPe"
    ALL = "all"


def get_positional_encodings(
        t_complex: CellComplex | SimplicialComplex | CellComplexBRep,
        pe_type: PositionalEncodingsType,
        length_positional_encodings: int,
) -> dict[int, Float[torch.Tensor, "n_dim length_positional_encodings"]]:
    match pe_type:
        case PositionalEncodingsType.HODGE_LAPLACIAN_EIGENVECTORS:
            pe_builder = HodgeLaplacianEigenvectorsPE()
        case PositionalEncodingsType.HODGE_LAPLACIAN_EIGENVALUES:
            pe_builder = HodgeLaplacianEigenvaluesPE()
        case PositionalEncodingsType.ZEROS:
            pe_builder = ZeroPE()
        case PositionalEncodingsType.TOPOLOGICAL_SLEPIANS:
            pe_builder = TopologicalSlepiansPE()
        case PositionalEncodingsType.RANDOM_WALKS:
            pe_builder = RandomWalkPE()
        case PositionalEncodingsType.HODGELETS:
            pe_builder = HodgeletsPE()
        case PositionalEncodingsType.BARYCENTRIC_SUBDIVISION_RANDOM_WALKS_GRAPH:
            pe_builder = BarycentricSubdivisionRandomWalkPE()
        case PositionalEncodingsType.BARYCENTRIC_SUBDIVISION_GRAPH_EIGENVECTORS:
            pe_builder = BarycentricSubdivisionEigenvectorsPE()
        case PositionalEncodingsType.ALL:
            pe_builder = AllPE()
        case _:
            raise ValueError("Non-recognized positional encoding type")
    return pe_builder.generate_positional_encodings(
        t_complex=t_complex, length_positional_encodings=length_positional_encodings
    )


class AllPE(BasePositionalEncodings):
    standard_pe_to_consider = {
        PositionalEncodingsType.HODGE_LAPLACIAN_EIGENVALUES,
        PositionalEncodingsType.HODGE_LAPLACIAN_EIGENVECTORS,
        PositionalEncodingsType.RANDOM_WALKS,
        PositionalEncodingsType.BARYCENTRIC_SUBDIVISION_RANDOM_WALKS_GRAPH,
        PositionalEncodingsType.BARYCENTRIC_SUBDIVISION_GRAPH_EIGENVECTORS,
        PositionalEncodingsType.HODGELETS,
        PositionalEncodingsType.TOPOLOGICAL_SLEPIANS,
    }

    def __init__(self, pe_to_consider: dict[PositionalEncodingsType, int] = None):
        if pe_to_consider is None:
            pe_to_consider = self.standard_pe_to_consider
        self.pe_to_consider = pe_to_consider

    def generate_positional_encodings(
            self,
            t_complex: CellComplex | SimplicialComplex | CellComplexBRep,
            length_positional_encodings: int,
    ) -> dict[int, Float[torch.Tensor, "n_dim length_positional_encodings"]]:
        # This is a special case because we consider all of them at the same time.
        positional_encodings = []
        length_each_pe = length_positional_encodings // len(self.pe_to_consider)
        extra_length = length_positional_encodings % len(self.pe_to_consider)
        for pe_type in self.pe_to_consider:
            positional_encodings.append(
                get_positional_encodings(
                    t_complex=t_complex,
                    pe_type=pe_type,
                    length_positional_encodings=length_each_pe,
                )
            )
        dims = positional_encodings[0].keys()  # We assume that all positional encodings have the same dimensions.
        pe = {i: torch.cat([positional_encodings[j][i] for j in range(len(positional_encodings))], dim=1) for i in dims}
        # If extra length is not zero, we simply add zeros to the end.
        if extra_length != 0:
            pe = {
                i: torch.cat(
                    [pe[i], torch.zeros(pe[i].shape[0], extra_length, device=pe[i].device)],
                    dim=1,
                )
                for i in dims
            }
        return pe
