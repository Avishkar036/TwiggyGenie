# Synthetic demo catalog

Every restaurant and dish in this directory is fictional. The records are
small, deterministic examples for local demonstrations and integration tests;
they do not describe real businesses, availability, or prices. Import them only
when explicitly requested with `--dataset-dir backend/data/synthetic_demo_catalog`.
The importer still defaults to the separately supplied `twiggy_genie_v1/`
directory when no directory is specified.

`R901` is open and has a vegetarian, Jain-friendly menu suitable for a complete
local cart and preview demonstration. `R902` is marked closed to exercise an
unavailable restaurant. `D9003` carries a peanut allergen and has a higher price
to exercise allergen and budget constraints. The schema has no per-dish
availability field, so unavailability is represented by the closed restaurant.
