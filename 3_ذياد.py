# =========================================================
# OUTLIER HANDLING - IQR METHOD
# =========================================================

class IQRClipper(BaseEstimator, TransformerMixin):

    def __init__(self, columns=None):

        self.columns = columns
        self.bounds_ = {}

    def fit(self, X, y=None):

        X = X.copy()

        columns = self.columns

        if columns is None:

            columns = X.select_dtypes(
                include=np.number
            ).columns.tolist()

        self.bounds_ = {}

        for col in columns:

            if col not in X.columns:
                continue

            values = pd.to_numeric(
                X[col],
                errors="coerce"
            ).dropna()

            if values.empty:
                continue

            Q1 = values.quantile(0.25)
            Q3 = values.quantile(0.75)

            IQR = Q3 - Q1

            lower = Q1 - 1.5 * IQR
            upper = Q3 + 1.5 * IQR

            self.bounds_[col] = (
                lower,
                upper
            )

        return self

    def transform(self, X):

        X = X.copy()

        for col, (lower, upper) in self.bounds_.items():

            if col in X.columns:

                X[col] = X[col].clip(
                    lower=lower,
                    upper=upper
                )

        return X


# =========================================================
# HELPER FUNCTIONS
# =========================================================

def heading(title):

    print("\n" + "=" * 72)
    print(title)
    print("=" * 72)


def save_plot(filename):

    plt.tight_layout()

    plt.savefig(
        os.path.join(OUT, filename),
        dpi=150
    )

    plt.close()


def evaluate(y_true, predictions):

    mse = mean_squared_error(
        y_true,
        predictions
    )

    return {

        "MSE": float(mse),

        "RMSE": float(np.sqrt(mse)),

        "MAE": float(
            mean_absolute_error(
                y_true,
                predictions
            )
        ),

        "R2": float(
            r2_score(
                y_true,
                predictions
            )
        )

    }


def make_preprocessor(
    numeric_features,
    categorical_features
):

    numeric_pipeline = Pipeline([

        (
            "imputer",
            SimpleImputer(
                strategy="median"
            )
        ),

        (
            "scaler",
            StandardScaler()
        )

    ])

    categorical_pipeline = Pipeline([

        (
            "imputer",
            SimpleImputer(
                strategy="most_frequent"
            )
        ),

        (
            "encoder",
            OneHotEncoder(
                handle_unknown="ignore",
                min_frequency=20
            )
        )

    ])

    return ColumnTransformer([

        (
            "num",
            numeric_pipeline,
            numeric_features
        ),

        (
            "cat",
            categorical_pipeline,
            categorical_features
        )

    ])


# =========================================================
# OUTLIER REPORT
# =========================================================

def report_outliers(X_train, columns):

    heading("OUTLIER DETECTION - IQR METHOD")

    report = []

    for col in columns:

        if col not in X_train.columns:
            continue

        values = pd.to_numeric(
            X_train[col],
            errors="coerce"
        ).dropna()

        if values.empty:
            continue

        Q1 = values.quantile(0.25)
        Q3 = values.quantile(0.75)

        IQR = Q3 - Q1

        lower = Q1 - 1.5 * IQR
        upper = Q3 + 1.5 * IQR

        count = (
            (values < lower) |
            (values > upper)
        ).sum()

        report.append({

            "Feature": col,

            "Outliers": int(count),

            "Lower Bound": float(lower),

            "Upper Bound": float(upper)

        })

        print(
            f"{col:<15} Outliers: {count}"
        )

    report_df = pd.DataFrame(report)

    report_df.to_csv(
        os.path.join(
            OUT,
            "outlier_report.csv"
        ),
        index=False
    )

    print("\nOutlier report saved.")

    return report_df


# =========================================================
# 4. CHRONOLOGICAL TRAIN / VALIDATION / TEST SPLIT
# =========================================================

heading("4. CHRONOLOGICAL DATA SPLIT")


X = df[NUM + CAT].copy()

y = df[TARGET].astype(float).copy()


n = len(df)


train_end = int(n * 0.64)

validation_end = int(n * 0.80)


X_train = X.iloc[
    :train_end
].copy()


y_train = y.iloc[
    :train_end
].copy()


X_validation = X.iloc[
    train_end:validation_end
].copy()


y_validation = y.iloc[
    train_end:validation_end
].copy()


X_test = X.iloc[
    validation_end:
].copy()


y_test = y.iloc[
    validation_end:
].copy()


print(
    "Training rows:",
    len(X_train)
)


print(
    "Validation rows:",
    len(X_validation)
)


print(
    "Test rows:",
    len(X_test)
)


# =========================================================
# 4.1 OUTLIER DETECTION & HANDLING
# =========================================================

heading("4.1 OUTLIER DETECTION & HANDLING")


OUTLIER_COLS = [

    "distance",
    "price",
    "temp",
    "clouds",
    "pressure",
    "rain",
    "humidity",
    "wind"

]


OUTLIER_COLS = [

    col for col in OUTLIER_COLS

    if col in NUM

]


outlier_report = report_outliers(
    X_train,
    OUTLIER_COLS
)


print("\nOutlier handling method: IQR Capping")

print("Outliers are detected using training data only.")

print("No rows will be deleted because of outliers.")

print("IQR clipping will be applied inside each model pipeline.")




# ===== app.py =====

# =========================================================
# 2. IQR CLIPPER
# Must match train_model.py
# =========================================================

class IQRClipper(BaseEstimator, TransformerMixin):

    def __init__(self, columns=None):

        self.columns = columns
        self.bounds_ = {}

    def fit(self, X, y=None):

        X = X.copy()

        columns = self.columns

        if columns is None:

            columns = X.select_dtypes(
                include=np.number
            ).columns.tolist()

        self.bounds_ = {}

        for col in columns:

            if col not in X.columns:
                continue

            values = pd.to_numeric(
                X[col],
                errors="coerce"
            ).dropna()

            if values.empty:
                continue

            Q1 = values.quantile(0.25)
            Q3 = values.quantile(0.75)

            IQR = Q3 - Q1

            lower = Q1 - 1.5 * IQR
            upper = Q3 + 1.5 * IQR

            self.bounds_[col] = (
                lower,
                upper
            )

        return self

    def transform(self, X):

        X = X.copy()

        for col, (lower, upper) in self.bounds_.items():

            if col in X.columns:

                X[col] = pd.to_numeric(
                    X[col],
                    errors="coerce"
                )

                X[col] = X[col].clip(
                    lower=lower,
                    upper=upper
                )

        return X


# Register class for Joblib compatibility
sys.modules["__main__"].IQRClipper = IQRClipper


# =========================================================
# 8. HELPER FUNCTIONS
# =========================================================

def get_default_number(feature, fallback):

    value = DEFAULTS.get(
        feature,
        fallback
    )

    try:

        value = float(value)

        if not np.isfinite(value):
            return fallback

        return value

    except (TypeError, ValueError):

        return fallback


def get_choices(feature, fallback):

    values = CHOICES.get(
        feature,
        fallback
    )

    values = [
        str(value)
        for value in values
        if value is not None
    ]

    values = sorted(
        set(values)
    )

    if not values:
        values = fallback

    return values


def get_numeric_input(feature, label, fallback, minimum=None):

    default = get_default_number(
        feature,
        fallback
    )

    if minimum is not None:
        default = max(minimum, default)

    return st.number_input(
        label,
        value=float(default),
        step=0.1,
        min_value=minimum
    )


