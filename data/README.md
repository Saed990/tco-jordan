# Data

All files are plain CSV. Prices are in Jordanian dinar (JOD) or fils (1 JOD = 1,000 fils); the model converts
at the official peg of 0.709 JOD per US dollar.

## used_car_adverts.csv
Asking prices of 1,693 used cars advertised on OpenSooq (jo.opensooq.com), collected between 2 June and
16 July 2026, for 13 models.

| Column | Meaning |
|---|---|
| `model` | Car model |
| `powertrain` | `ICE` (gasoline), `HEV` (full hybrid) or `BEV` (battery electric) |
| `age_years` | Age of the car in years when advertised |
| `price_jod` | Asking price, JOD |

Mileage, trim and condition are not included: most advertisements do not report mileage reliably, and those
that do give a range. The depreciation model uses the 1,116 listings of cars up to 15 years old.

## gasoline_prices.csv
Official Octane-90 gasoline price in Jordan, September 2012 to September 2026 (174 announcements).

| Column | Meaning |
|---|---|
| `date` | Date from which the price applied |
| `octane90_fils_per_litre` | Price, fils per litre |
| `source` | JoPetrol historical price list (to August 2025) or the monthly announcements of the fuel pricing committee |

## cpi_jordan.csv
Consumer price index of Jordan, 2010 = 100, 2010-2025 (World Bank, World Development Indicators,
series FP.CPI.TOTL). Used to express past gasoline prices in 2026 prices; 2026 is assumed to be 2% above 2025.

## survey_respondents.csv and survey_repairs.csv
Anonymous online survey of car owners in Jordan, two waves (November-December 2025 and June 2026), 70 responses.
Free-text answers were translated from Arabic and coded; timestamps and the raw answers are not published.

`survey_respondents.csv`, one row per respondent:

| Column | Meaning |
|---|---|
| `respondent_id` | Anonymous identifier |
| `survey_wave` | Wave 1 or Wave 2 |
| `vehicle_make`, `vehicle_model`, `model_year`, `vehicle_age_years` | Vehicle |
| `powertrain` | Gasoline, Hybrid or Electric, as reported |
| `powertrain_note` | Note where the reported powertrain is uncertain (possible plug-in hybrid) |
| `purchase_price_JOD`, `purchase_channel`, `under_warranty` | Purchase |
| `annual_maint_band_JOD` and `maint_band_*` | Reported maintenance and repair spending in the last year (band, bounds, mid-point) |
| `n_repair_items`, `n_repair_items_with_cost` | Number of repairs listed, and of those with a cost |
| `include_in_analysis` | `Yes`; `Review` (implausible price or missing model year: excluded from tests that need the price or the age); `No` (no vehicle) |
| `review_reason` | Reason for `Review` or `No` |

`survey_repairs.csv`, one row per reported repair: `respondent_id`, `powertrain`, `model_year`,
`repair_item_EN`, `component_category`, `cost_JOD`, `cost_reported`, `frequency`, `notes`.

## Workshop data
The replacement prices of the hybrid and traction batteries reported by a local maintenance workshop are in
`tco/workshop.py`. The published repair-and-maintenance ratios used for the HEV and BEV, with their sources,
are in `tco/repair_maintenance.py`; the level for the gasoline car is the mean of `maint_band_mid_JOD` over
gasoline and hybrid respondents in `survey_respondents.csv` (answers above JOD 1,000 are recorded as 1,000).
