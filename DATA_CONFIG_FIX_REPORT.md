# KeyError: 'data' Fix Report

## Problem
The workflow was failing with:
```
KeyError in file "rules/common.smk", line 164:
'data'
```

This occurred when Snakemake tried to load the workflow configuration, specifically when attempting to call `dataset_version()` function which requires `config["data"]` section with:
1. `version_files`: List of paths to data version metadata files
2. Dataset-specific configs: One entry for each dataset used in the workflow

## Solution
Added a complete `data` section to `config/config.default.yaml` with:

1. **version_files**: Points to `data/versions.csv` which already existed in the repository and contains comprehensive metadata for 60+ datasets including versions, sources, and URLs.

2. **Dataset configurations**: Added configuration for all 60 datasets used in the workflow, each specifying:
   - `source`: 'archive', 'primary', or 'build' - determines where data is retrieved from
   - `version`: "latest" - tells the workflow to use the latest available version from versions.csv

The dataset configurations were generated from the existing versions.csv file, with logic to prefer:
- Versions marked as both "latest" and "supported" (most stable)
- Archive source when available for supported versions (more reliable than primary sources)

## Files Changed

### config/config.default.yaml
- Added complete `data` section (lines 32-144) with all 60 dataset configurations
- Datasets include cutout, osm, eurostat_balances, worldbank_*, costs, powerplants, etc.
- All use the latest available versions marked as "supported" in versions.csv

## Verification
Configuration now loads successfully:
```
Using workflow specific profile profiles\default for setting default command line arguments.
Config file config/config.default.yaml is extended by additional config specified via the command line.
Config file config/plotting.default.yaml is extended by additional config specified via the command line.
```

The workflow continues to parse rules (next error is unrelated to config validation).

## Technical Details

The `dataset_version()` function in `rules/common.smk` loads data version metadata at runtime by:
1. Reading version_files (CSV format) to get available versions
2. Looking up the dataset config in `config["data"][dataset_name]`
3. Matching requested source/version against versions.csv
4. Returning folder path and metadata for the data

Without the data section in config, step 2 would fail with KeyError.

## Notes
- The data/versions.csv file is maintained separately and should be updated when new datasets or versions are added
- The data section is automatically valid if datasets in versions.csv have "supported" versions available
- Future dataset additions should follow the same pattern: add to versions.csv and config["data"]
