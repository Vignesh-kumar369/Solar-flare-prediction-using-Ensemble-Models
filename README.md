# Solar Flare Prediction Using Ensemble Models

The earlier `README.md` and the notebooks archived in `legacy/` (preserving commit `a9c5d62` under tag `legacy-notebooks-2026-10`) come from a flare-labeling, data-coverage, and evaluation pipeline that was later found to be invalid, so their reported numbers should not be used.

Known problems in the earlier pipeline include a flare catalog that covered only 2013 to 2014, so all 2015 records were labeled no flare; labels overwritten in overlapping 24-hour windows; incomplete SHARP downloads; and decision thresholds tuned on the test set.

A rebuilt pipeline with chronological and region-grouped evaluation will be added after verification.

## Data Acknowledgments

We acknowledge the NASA Solar Dynamics Observatory (SDO) mission, the HMI science team, the Joint Science Operations Center (JSOC) at Stanford University (`hmi.sharp_720s` and `all_harps_with_noaa_ars.txt`), and the NOAA Space Weather Prediction Center (SWPC) for public solar magnetic and flare catalog data.
