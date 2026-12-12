
import os
import json
import csv
from pathlib import Path

from pyspark.sql import SparkSession
from pyspark.sql.functions import (
    col, trim, lower, regexp_replace, when
) #This imports are used for spark data processing.

from pyspark.ml import Pipeline
from pyspark.ml.feature import (
    StringIndexer, OneHotEncoder, VectorAssembler
) #This imports ared use to prepare data for machine learning.

from pyspark.ml.classification import (
    DecisionTreeClassifier, RandomForestClassifier
) #This imports are used to train machine learning models for classification.

from pyspark.ml.evaluation import MulticlassClassificationEvaluator #This  evaluates the classification model usage.


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT = Path(r"C:\Car Acceptability Prediction")
DATA = PROJECT / "data" / "cars.csv"
OUTPUT = PROJECT / "output"
OUTPUT.mkdir(parents=True, exist_ok=True)

CSV_OUTPUT = OUTPUT / "cleaned_labeled_data.csv"

if not DATA.exists():
    raise FileNotFoundError(f"Dataset not found: {DATA}")
#It check the whether the dataset exists or not. If not, it raises a FileNotFoundError.

# PowerShell collects user input before starting Spark.
input_text = os.environ.get("CAR_INPUT_JSON")

if not input_text:
    raise RuntimeError(
        "Car details were not supplied. Run run_prediction.ps1 "
        "instead of running spark-submit directly."
    )
#It checks if the required input is provided.

car = json.loads(input_text)

required = [
    "company", "model", "mileage", "engine", "capacity",
    "horsepower", "speed", "acceleration", "fuel", "torque"
]

for key in required:
    if key not in car or str(car[key]).strip() == "":
        raise ValueError(f"Missing car detail: {key}")
#It checks if all required car details are provided.

for key in ["capacity", "horsepower", "speed", "acceleration", "torque"]:
    car[key] = float(car[key])
    if car[key] <= 0:
        raise ValueError(f"{key} must be greater than zero.")
#It checks if the numeric car details are valid and greater than zero "300 -> 300.0".

car["fuel"] = str(car["fuel"]).strip().lower() #It normalizes the fuel type to lowercase and removes any leading or trailing whitespace.

# ============================================================
# START SPARK
# ============================================================

spark = (
    SparkSession.builder
    .appName("Car Acceptability Prediction")
    .master("local[*]")
    .getOrCreate()
)
#It initializes a Spark session for data processing.

spark.sparkContext.setLogLevel("ERROR")

try:
    print("\n" + "=" * 60)
    print(" CAR ACCEPTABILITY PREDICTION USING APACHE SPARK MLlib")
    print("=" * 60)

    # --------------------------------------------------------
    # 1. LOAD DATA
    # --------------------------------------------------------

    raw = (
        spark.read
        .option("header", True)
        .option("inferSchema", False)
        .csv(str(DATA))
    ) #It loads the dataset CSV file into a Spark DataFrame.

    print("\n1. DATASET INFORMATION")
    print("Total records:", raw.count())
    raw.printSchema()
    raw.show(5, truncate=False)

    # --------------------------------------------------------
    # 2. CLEAN DATA
    # --------------------------------------------------------

    df = raw.select(
        trim(col("Engines")).alias("engine"),
        col("CC/Battery Capacity").alias("capacity_raw"),
        col("HorsePower").alias("hp_raw"),
        col("Total Speed").alias("speed_raw"),
        col("Performance(0 - 100 )KM/H").alias("accel_raw"),
        col("Fuel Types").alias("fuel"),
        col("Torque").alias("torque_raw")
    ) #It selects and renames relevant columns from the raw DataFrame for further processing.

    def numeric_value(column_name):
        cleaned = regexp_replace(
            lower(trim(col(column_name))), ",", ""
        )
        return regexp_replace(
            cleaned, r"[^0-9.].*$", ""
        ).cast("double")
# This function converts text containing numerical values into a numerical data type.

    df = (
        df.withColumn("capacity", numeric_value("capacity_raw"))
          .withColumn("horsepower", numeric_value("hp_raw"))
          .withColumn("speed", numeric_value("speed_raw"))
          .withColumn("acceleration", numeric_value("accel_raw"))
          .withColumn("torque", numeric_value("torque_raw"))
          .withColumn("fuel", lower(trim(col("fuel"))))
    )

    numeric_columns = [
        "capacity", "horsepower", "speed",
        "acceleration", "torque"
    ]

    for name in numeric_columns:
        df = df.withColumn(
            name,
            when((col(name) > 0) & (col(name) < 100000), col(name))
        ) #checks whether each numerical value >0<1L.

    df = df.filter(
        col("fuel").isNotNull() & (trim(col("fuel")) != "")
    ) #Remove invalid fuel values.

    for name in numeric_columns:
        df = df.filter(col(name).isNotNull()) #Remove invalid numerical values.

    print("\n2. CLEANED DATA")
    print("Usable records:", df.count())
    df.select(
        "capacity", "horsepower", "speed",
        "acceleration", "fuel", "torque"
    ).show(10, truncate=False)

    # --------------------------------------------------------
    # 3. GENERATE PROJECT LABELS
    # --------------------------------------------------------
    # These are performance tiers defined for this project,
    # not official quality or safety labels.

    df = df.withColumn(
        "performance_score",
        col("horsepower") / 100.0
        + col("speed") / 100.0
        + 10.0 / col("acceleration")
        + col("torque") / 200.0
    ) #It calculates the performance score.

    df = df.withColumn(
        "label",
        when(col("performance_score") >= 10, "vgood")
        .when(col("performance_score") >= 7, "good")
        .when(col("performance_score") >= 4, "acc")
        .otherwise("unacc")
    )

    print("\n3. GENERATED CATEGORY COUNTS")
    df.groupBy("label").count().orderBy("label").show()

    # --------------------------------------------------------
    # 4. SPLIT DATA AND PREPARE FEATURES
    # --------------------------------------------------------

    train, test = df.randomSplit([0.8, 0.2], seed=42) # Divides dataset into 80% for training, 20% for testing.

    print("Training records:", train.count())
    print("Testing records:", test.count())

    fuel_indexer = StringIndexer(
        inputCol="fuel",
        outputCol="fuel_index",
        handleInvalid="keep"
    ) #It checks the fuel type.

    encoder = OneHotEncoder(
        inputCols=["fuel_index"],
        outputCols=["fuel_vector"]
    ) #It converts the fuel type into a one-hot encoded vector.

    assembler = VectorAssembler(
        inputCols=[
            "capacity", "horsepower", "speed",
            "acceleration", "torque", "fuel_vector"
        ],
        outputCol="features"
    )

    label_indexer = StringIndexer(
        inputCol="label",
        outputCol="label_index",
        stringOrderType="alphabetAsc"
    )

    evaluator = MulticlassClassificationEvaluator(
        labelCol="label_index",
        predictionCol="prediction",
        metricName="accuracy"
    )

    # --------------------------------------------------------
    # 5. TRAIN AND COMPARE MODELS
    # --------------------------------------------------------

    classifiers = [
        ("Decision Tree", DecisionTreeClassifier(
            labelCol="label_index",
            featuresCol="features",
            maxDepth=8,
            seed=42
        )),
        ("Random Forest", RandomForestClassifier(
            labelCol="label_index",
            featuresCol="features",
            numTrees=100,
            maxDepth=8,
            seed=42
        ))
    ]

    best_model = None
    best_name = None
    best_accuracy = -1.0

    for name, classifier in classifiers:
        pipeline = Pipeline(stages=[
            fuel_indexer, encoder, assembler,
            label_indexer, classifier
        ])

        model = pipeline.fit(train)
        predictions = model.transform(test)
        accuracy = evaluator.evaluate(predictions)

        print("\n" + "=" * 50)
        print(name.upper())
        print("=" * 50)
        print(f"Accuracy: {accuracy:.4f}")

        for metric in ["weightedPrecision", "weightedRecall", "f1"]:
            value = MulticlassClassificationEvaluator(
                labelCol="label_index",
                predictionCol="prediction",
                metricName=metric
            ).evaluate(predictions)
            print(f"{metric}: {value:.4f}")

        print("\nSample predictions:")
        label_names = model.stages[3].labels

        predictions.select(
            "label", "prediction"
        ).show(10, truncate=False)

        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best_model = model
            best_name = name
#It compares the accuracy of the current model with the highest accuracy found so far.

    print("\nBest model:", best_name)
    print(f"Best test accuracy: {best_accuracy:.4f}")

    # --------------------------------------------------------
    # 6. PREDICT THE USER'S CAR
    # --------------------------------------------------------

    new_car = spark.createDataFrame(
        [(
            car["engine"],
            car["capacity"],
            car["horsepower"],
            car["speed"],
            car["acceleration"],
            car["fuel"],
            car["torque"],
            "acc"
        )],
        [
            "engine", "capacity", "horsepower", "speed",
            "acceleration", "fuel", "torque", "label"
        ]
    )

    result = best_model.transform(new_car).first()
    label_names = best_model.stages[3].labels
    predicted_category = label_names[int(result["prediction"])]

    print("\n" + "=" * 60)
    print("             CAR DETAILS AND RESULT")
    print("=" * 60)
    print("Company:", car["company"])
    print("Model:", car["model"])
    print("Mileage (km/l):", car["mileage"])
    print("Engine:", car["engine"])
    print("Capacity (cc):", car["capacity"])
    print("Horsepower:", car["horsepower"])
    print("Maximum speed (km/h):", car["speed"])
    print("Acceleration (seconds):", car["acceleration"])
    print("Fuel:", car["fuel"])
    print("Torque (Nm):", car["torque"])
    print("Predicted category:", predicted_category)

    if predicted_category == "vgood":
        print("\nFINAL RECOMMENDATION: PERFECT")
    else:
        print("\nFINAL RECOMMENDATION: CHOOSE ANOTHER CAR OR ANOTHER MODEL")

    print(
        "\nNote: The categories are generated by project-defined "
        "performance rules. They are not official safety ratings."
    )

    # --------------------------------------------------------
    # 7. SAVE CLEANED DATASET USING PYTHON CSV
    # --------------------------------------------------------

    export_df = df.drop("performance_score")
    rows = export_df.collect()

    with open(
        CSV_OUTPUT, "w", newline="", encoding="utf-8-sig"
    ) as file:
        writer = csv.writer(file)
        writer.writerow(export_df.columns)
        for row in rows:
            writer.writerow(row)

    print("\nCleaned dataset saved:", CSV_OUTPUT)
    print("Saved records:", len(rows))
    print("\nPrediction and training completed.")

finally:
    spark.stop()
