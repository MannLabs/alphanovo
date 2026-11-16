# Confidence heads

AlphaNovo ranks predictions by a score: the geometric mean of the token probabilities. The score orders
predictions well but is not a probability of being correct. The confidence heads add one: a peptide confidence
and a confidence for every residue.

The heads read the trained model without changing it. The peptide confidence starts from the score and
the heads learn a correction to it, so unfitted heads rank predictions as the score does. A predicted peptide is passed once through both decoders
with teacher forcing; the heads see the decoder states and token probabilities of that pass
(`alphanovo/model/confidence.py`). Because the encoder and decoders stay frozen, heads can be fitted onto any
trained checkpoint.

Fitting needs labelled spectra whose peptides the model has not seen in training, otherwise the heads learn the
confidence of memorised peptides. A prediction counts as correct when it equals the reference residue for
residue; tokens of identical mass, such as leucine and isoleucine, are interchangeable.

`fit_confidence_head.py` has three steps, described in its module docstring:

```bash
uv run python -m experiments.confidence_head.fit_confidence_head extract <labelled.hdf> <evidence.pt> -- <hydra overrides>
uv run python -m experiments.confidence_head.fit_confidence_head fit <output_dir> <evidence.pt> --checkpoint <trained.ckpt>
uv run python -m experiments.confidence_head.fit_confidence_head evaluate <output_dir>/confidence_head.pt <other_evidence.pt> <table.csv>
```

`fit` writes a copy of the checkpoint that contains the heads. Inference with that checkpoint and
`model.confidence_head.enabled=true` adds the columns `peptide_confidence` and `residue_confidence` to the
predictions; the `score` column is unchanged.
