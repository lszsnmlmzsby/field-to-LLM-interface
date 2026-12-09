# Data sources

## Complete sources

The generative experiment uses INS-Tracer and three pinned The Well datasets. The manifests in `configs/source_manifests/` list the complete HDF5 files for each The Well source.

| Source | HDF5 bytes | Grid | Train / validation / test files |
| --- | ---: | --- | --- |
| Acoustic Scattering Inclusions | 291,873,226,752 | 256×256 | 28 / 4 / 4 |
| Euler OpenBC | 2,647,658,116,720 | 512×512 | 100 / 20 / 20 |
| Gray–Scott | 157,940,711,424 | 128×128 | 6 / 6 / 6 |
| INS-Tracer | 20,250,643,760 | 128×128 | One file, split by trajectory |

These sources occupy approximately 3.118 TB in decimal units. QA crops, prepared training arrays, checkpoints, and run outputs have separate paths. The [README](../README.md#data) gives the crop allocation and download commands.

The MCQ experiment uses the complete official PDEBench file `2D_CFD_Turb_M0.1_Eta1e-08_Zeta1e-08_periodic_512_Train.hdf5`. Its download endpoint is [DaRUS datafile 164685](https://darus.uni-stuttgart.de/api/access/datafile/164685), and its published MD5 is `844555000d342d2947162c6cf46798e7`. It contains 1,000 trajectories, 21 stored times, and four scalar variables on a 512×512 grid.

## Field layouts

| Source | Scalar fields | Vector fields |
| --- | --- | --- |
| Acoustic | `t0_fields/pressure`, `density`, `speed_of_sound` | `t1_fields/velocity` |
| Euler | `t0_fields/density`, `pressure`, `energy` | `t1_fields/momentum` |
| Gray–Scott | `t0_fields/A`, `B` | — |
| INS-Tracer | `sol/u`, `sol/v`, `sol/b` | Read as individual scalar fields |
| PDEBench CFD | `density`, `pressure`, `Vx`, `Vy` | Read as individual scalar fields |

The Well dynamic scalars use `[N,T,H,W]`, vectors use `[N,T,H,W,C]`, and static material fields use `[N,H,W]`. The reader selects the trajectory, frame, and component using HDF5 metadata. Each sampled crop is standardized with its own mean and standard deviation.

## Integrity and splits

Downloaders verify the complete source before QA construction. The Well manifests pin the repository revision, file list, byte sizes, and publisher digest type. Verification receipts record the file hashes and HDF5 inspection. `download-well --verify-only` checks existing files; adding `--rehash` recomputes hashes and finite-value checks. INS-Tracer and PDEBench downloads also produce source-verification records.

The Well keeps its official train/validation/test assignments. INS-Tracer and PDEBench use disjoint 800/100/100 trajectory partitions. QA manifests record source identities, partitions, crop coordinates, and question-generation settings. Prepared caches reference these manifests and the tokenizer identity.
