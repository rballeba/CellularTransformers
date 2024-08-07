from enum import Enum


class PositionalEncodingsType(Enum):
    HODGE_LAPLACIAN_EIGENVECTORS = "HodgeLapEig"
    ZEROS = "zeros"
    TOPOLOGICAL_SLEPIANS = "TopoSlepiansPE"
    RANDOM_WALKS = "RWPe"
    HODGELETS = "HodgeletsPE"
    BARYCENTRIC_SUBDIVISION_GRAPH_EIGENVECTORS = "BSPe"
    BARYCENTRIC_SUBDIVISION_RANDOM_WALKS_GRAPH = "RWBSPe"
    
