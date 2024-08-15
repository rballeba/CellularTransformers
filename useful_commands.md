Train cellular transformer on PCQM4Mv2 (from src folder):

```bash
python3 ./MultipleExperimentsCellTransformer.py ../configs/experiments/PCQM4Mv2CellTransformer.yaml --gpus 0 -p HodgeLapEig -p BSPe -p RWBSPe -p RWPe -p zeros -p TopoSlepiansPE -p HodgeletsPE -m sum -m product -m none -f
```