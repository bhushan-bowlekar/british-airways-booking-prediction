# British Airways Data Science Project

Two data science tasks from the British Airways virtual job simulation on Forage:

1. **Lounge demand planning** (Excel): estimate what share of passengers in each lounge tier the airport needs to plan for, grouped by time of day and destination region.
2. **Customer booking prediction** (Python): predict which customers will complete a flight booking, and find out what drives that decision.

---

## Task 1: Lounge eligibility lookup

### Goal
Build a lookup table that lets the airport estimate lounge demand for any flight schedule without needing flight-by-flight detail.

### Data
`British Airways Summer Schedule Dataset - Forage Data Science Task 1.xlsx` has 10,000 summer-schedule flights with 17 columns, including:

- `FLIGHT_DATE` = date of the flight
- `FLIGHT_TIME` = scheduled departure time
- `TIME_OF_DAY` = time slot of departure (Morning, Lunchtime, Afternoon, Evening)
- `AIRLINE_CD` = airline code (BA)
- `FLIGHT_NO` = flight number
- `DEPARTURE_STATION_CD` = departure airport code (LHR)
- `ARRIVAL_STATION_CD` = arrival airport code
- `ARRIVAL_COUNTRY` = country of the arrival airport
- `ARRIVAL_REGION` = region of the arrival airport (Europe, North America, Asia, Middle East)
- `HAUL` = flight distance category (SHORT or LONG)
- `AIRCRAFT_TYPE` = aircraft model used for the flight
- `FIRST_CLASS_SEATS` = number of first class seats
- `BUSINESS_CLASS_SEATS` = number of business class seats
- `ECONOMY_SEATS` = number of economy seats
- `TIER1_ELIGIBLE_PAX` = number of passengers eligible for Tier 1 lounge
- `TIER2_ELIGIBLE_PAX` = number of passengers eligible for Tier 2 lounge
- `TIER3_ELIGIBLE_PAX` = number of passengers eligible for Tier 3 lounge

### Approach
For each country region how many passengers going to access lounge for each time slot and this will calculate for each tier in percentage terms

```
(grouping on TIME_OF_DAY  and ARRIVAL_REGION w.r.to each tier /grouping TIME_OF_DAY w.r.to each tier) * 100
```

Time of day was chosen because lounges have to be staffed for each part of the day, and the mix of destinations within each slot tells the airport which passengers they will be serving.

### Key findings
findings submited using excel file where have this solutions:

<p align="center">
  <img src="images/task1_lounge_eligibility_lookup.png" alt="Lounge eligibility lookup table" width="49%" />
  <img src="images/task1_justification.png" alt="Justification" width="49%" />
</p>

The full table and the written justification are in `Lounge Eligibility Lookup Template - Task 1_my_solution.xlsx`.

---

## Task 2: Predicting customer bookings

### Goal
British Airways wants to identify customers who are likely to book **before** they make the decision, so it can target them with marketing and avoid spending on customers who won't book.

This is a binary classification problem (`booking_complete`: 1 = booked, 0 = did not book). Because the aim is to catch as many real bookers as possible, the main metric is **recall for class 1**, followed by F1, ROC-AUC and PR-AUC.

### Data
`customer_booking.csv` has 50,000 booking sessions with 14 columns:

- `num_passengers` = number of passengers travelling
- `sales_channel` = sales channel booking was made on
- `trip_type` = trip type (Round Trip, One Way, Circle Trip)
- `purchase_lead` = number of days between travel date and booking date
- `length_of_stay` = number of days spent at destination
- `flight_hour` = hour of flight departure
- `flight_day` = day of week of flight departure
- `route` = origin -> destination flight route
- `booking_origin` = country from where booking was made
- `wants_extra_baggage` = if the customer wanted extra baggage in the booking
- `wants_preferred_seat` = if the customer wanted a preferred seat in the booking
- `wants_in_flight_meals` = if the customer wanted in-flight meals in the booking
- `flight_duration` = total duration of flight (in hours)
- `booking_complete` = flag indicating if the customer completed the booking

After removing 719 duplicates and 78 rows with an unknown booking origin, **49,203 rows** remain. The target is **highly imbalanced**: about 15% booked and 85% did not.

### Approach

**1. EDA and feature engineering** (`1.EDA_Feature_Engineering.ipynb`)
- Mapped `sales_channel` to 1/0 and `flight_day` to 1 to 7.
- Dropped `trip_type`, since 99% of trips are RoundTrip.
- Added **cyclical encoding** for `flight_hour` (`flight_takeoff_hour_sin`, `flight_takeoff_hour_cos`) so the model treats 23:00 and 00:00 as neighbours.
- Used an 80/20 train/test split (`random_state=42`). All transforms were fitted on the training set only, and the results were saved to `generated_data/`.
- After train test split below transformation will done
- Applied a `log1p` transform to the right-skewed `purchase_lead` and `length_of_stay`. For `length_of_stay`.
- Grouped rare categories (20 or fewer rows in the training set) of `route` (799 values down to 335) and `booking_origin` (103 down to 34) into `other`.
- Split `route` into `origin` and `destination` airports.

**2. Modelling experiments** (notebooks 2 to 5)

Every experiment uses the same pipeline: `TargetEncoder` for high-cardinality categoricals, `StandardScaler` for continuous features, and a `RandomForestClassifier` (200 trees, `max_depth=15`, `class_weight='balanced'`). Each is evaluated on the held-out test set and with 5-fold cross-validation.

**Experiments performed:**

- **exp1** - drop `origin`, `destination`, `flight_hour` and target encoding on `route`
- **exp2** - drop `origin`, `destination`, `flight_takeoff_hour_sin`, `flight_takeoff_hour_cos` and target encoding on `route`
- **exp3** - drop `route`, `flight_hour` and target encoding on `origin`, `destination`
- **exp4** - drop `route`, `flight_takeoff_hour_sin`, `flight_takeoff_hour_cos` and target encoding on `origin`, `destination`

**Comparison of all 4 experiments (Test set):**

| Metric | exp1 | exp2 | exp3 | exp4 |
|---|---|---|---|---|
| Accuracy | **0.7854** | 0.7797 | 0.7834 | 0.7837 |
| Precision | **0.3577** | 0.3494 | 0.3517 | 0.3553 |
| Recall (class 1) | 0.5749 | 0.5756 | 0.5590 | **0.5763** |
| Recall (class 0) | 0.8217 | 0.8149 | **0.8221** | 0.8195 |
| F1 | **0.4410** | 0.4348 | 0.4318 | 0.4396 |
| ROC-AUC | 0.7890 | 0.7885 | 0.7908 | **0.7925** |
| PR-AUC | 0.3782 | **0.3802** | 0.3708 | 0.3797 |

Best value in each row is in **bold**.

### Results
All four set-ups perform within about 1 to 2 points of each other, so the choice of encoding matters much less than the model itself. **Experiment 1** was used as the final model.

**Test confusion matrix (Experiment 1):**

<p align="center">
  <img src="images/task2_confusion_matrix.png" alt="Test confusion matrix" width="60%" />
</p>

**Observation**

Our main objective is to correctly predict booking customers, so we mainly focus on Recall for Class 1. Our Recall is 57%, which means out of 1,449 actual booking customers, we correctly predicted 833 customers. This will help British Airways identify potential booking customers in advance and prepare for further activities.

We can also focus on non-booking customers, where Recall for Class 0 is 82%. This means out of 8,392 actual non-booking customers, we correctly predicted 6,896 customers.

This is also important because if we can correctly identify customers who are not likely to book, British Airways can avoid spending unnecessary money on marketing campaigns targeting them.

So, we need to focus on both:

- **Class 1 Recall:** To identify more potential booking customers early so British Airways can target them through marketing campaigns.
- **Class 0 Recall:** To identify non-booking customers and avoid unnecessary marketing expenses.

**Feature importance (Experiment 1):**

<p align="center">
  <img src="images/task2_feature_importance.png" alt="Feature importance" width="80%" />
</p>

Most important features -
  - num_passengers, means How many customers doing booking whether it is individual or group have importance
  - other 2 following important features are sales_channel and wants_extra_baggage, indicate that booking source(internet or mobile) and customer baggage carrying requirement plays crucial role in flights booking

### PowerPoint submission
The task asked for a one-slide PowerPoint summary of the results (`PowerPoint Template - Task 2.pptx`):

<p align="center">
  <img src="images/task2_powerpoint_results.png" alt="PowerPoint results slide" width="90%" />
</p>

### Possible next steps
- Tune the decision threshold to trade precision for higher recall.
- Try gradient boosting (XGBoost, LightGBM) and hyperparameter search.
- Reduce overfitting with shallower trees or larger `min_samples_leaf`.

---

## Project structure

```
Data_science_project_British_Airways/
├── README.md
├── images/
│   ├── task1_lounge_eligibility_lookup.png
│   ├── task1_justification.png
│   ├── task2_confusion_matrix.png
│   ├── task2_feature_importance.png
│   └── task2_powerpoint_results.png
├── task1/
│   ├── British Airways Summer Schedule Dataset - Forage Data Science Task 1.xlsx
│   ├── Lounge Eligibility Lookup Template - Task 1.xlsx              # blank template
│   └── Lounge Eligibility Lookup Template - Task 1_my_solution.xlsx  # completed lookup + justification
└── task2/
    ├── customer_booking.csv                  # raw booking data
    ├── 1.EDA_Feature_Engineering.ipynb       # EDA, cleaning, feature engineering, train/test split
    ├── 2.Experiment 1.ipynb                  # route + cyclical hour
    ├── 3.Experiment 2.ipynb                  # route + raw hour
    ├── 4.Experiment 3.ipynb                  # origin/destination + cyclical hour
    ├── 5.Experiment 4.ipynb                  # origin/destination + raw hour
    ├── PowerPoint Template - Task 2.pptx     # one-slide summary of results
    └── generated_data/                       # outputs of notebook 1
        ├── X_train.csv, X_test.csv
        ├── Y_train.csv, Y_test.csv
        └── temp_df.csv
```

## Setup

Requires Python 3.9 or later.

```bash
git clone <your-repo-url>
cd Data_science_project_British_Airways

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

pip install numpy pandas matplotlib seaborn scikit-learn category_encoders openpyxl jupyter
```

## Usage

**Task 1:** open `task1/Lounge Eligibility Lookup Template - Task 1_my_solution.xlsx` in Excel. The lookup table is on the first sheet and the justification is on the second.

**Task 2:** run the notebooks in order from inside `task2/`, because they use relative paths:

```bash
cd task2
jupyter notebook
```

1. `1.EDA_Feature_Engineering.ipynb` cleans the data and writes the train/test files to `generated_data/`.
2. `2.Experiment 1.ipynb` to `5.Experiment 4.ipynb` each load `generated_data/`, then train and evaluate one model set-up.

The `generated_data/` files are already included, so you can run any experiment notebook directly.

## Tech stack
Python · pandas · NumPy · scikit-learn · category_encoders · Matplotlib · Seaborn · Jupyter · Excel
