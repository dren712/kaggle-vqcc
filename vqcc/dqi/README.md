# DQI generator for the 32.85306 package

Source: [Tony Li's task generators](https://www.kaggle.com/datasets/tonylica/quantum-ai-32-85306-task-generators)
(Apache-2.0; see [LICENSE](LICENSE) and [NOTICE](NOTICE)). This checkout accepts other Kickmix builds
only if they reproduce the pinned output bytes.

From the repository root, with Kickmix, NumPy, and the competition data
installed as described in the top-level README:

```sh
scripts/regenerate_verify_dqi.sh data/dqi-build
```

This rebuilds `dqi.kmb` and writes the official verifier's 102,400-shot reports
for the default salt and `private_audit_1` in the output directory.
Override the Python executable with `PYTHON` or the verifier path with
`DQI_VERIFIER`. The 32.85306 release is a baseline, not an apex improvement.

`python build.py OUTPUT_FILE` builds the release DQI from source. The pinned bytes were reproduced with the PyPI `kickmix==1.0.0` wheel under CPython 3.10. Tony's original build used the competition SDK (Linux x86-64, CPython 3.13.6, SDK SHA-256 `c66b3216c4029e0cdfd09054306aa0feadf53ab2f50c1164e37f752874e5005e`).

```sh
export PYTHONPATH=/path/to/competition/kickmix
python build.py /path/to/output/dqi.kmb
python build.py --pa001 /path/to/output/compact-pa001.kmb
```

The second command builds the compact lambda-only PA001 parent from submission 58622653. Both commands resolve sources relative to the script, assemble offline, check the expected digest, and place temporary files beside the output. Allow about 2 GB of free disk and 1.5 GiB of memory for one build.

| Variant | Instructions | Static Toffoli-like gates | SHA-256 |
| --- | ---: | ---: | --- |
| Release | 69,782,188 | 318,972 | `4b5721411adc239f61fc11c773a2358b75dfe7cb15586efae4f0459c77d77e52` |
| Compact PA001 | 69,650,533 | 319,028 | `3e07963167749b42bcffe51a6e6a441bdcc0cf1009e1a7439ef189e9a981e730` |

## Baseline verification

The official verifier returned `PASS` for the 900-qubit release on both salts
with 102,400 shots each:

| Salt | Mean Toffolis | Value / phase errors | Repetition factor | Cost |
| --- | ---: | ---: | ---: | ---: |
| Default | 316131.2215625 | 0 / 0 | 1.1912604648115832 | 305041647011.3978 |
| `private_audit_1` | 316134.294921875 | 1 / 0 | 1.1967314991687559 | 306445573647.4156 |

The default cost is 1.0002279367× the target public apex of 304972132671.94635.

## Source layout

- `selector.py` maps input bits to 4,024 twelve-bit residuals, sorts them with an odd-even sorting network, selects lambda, and clears mu. It also emits the gauge application, root-1330 phase contribution, and final gauge restoration. Each row of `selector/residual_maps.tsv` gives one input word’s twelve GF(2) parity masks for one residual.
- `arithmetic.py` synthesizes the four D16 substitutions. Each row of an input-form table defines two XOR parities. Their product toggles the outputs selected by the matching output mask. All four sites reuse the same 70-term formula. They also share the input forms of an 84-term companion block with site-specific output masks. Each wiring JSON maps mask positions to physical qubits.
- `stages.json` orders the decoder and selects the original or replacement source at each field site. The inherited decoder and the instructions around the generated products, including measurement and phase handling, are recovered native KMX assembly. The upstream optimizer that chose the formulas was not recovered. Use `xz -dc` to read a KMX stage or decompress, edit, and recompress it.
