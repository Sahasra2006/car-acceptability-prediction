
$ErrorActionPreference = "Stop"     
$project = "C:\Car Acceptability Prediction"

function Read-PositiveNumber($message) {
    while ($true) {
        $value = Read-Host $message
        $number = 0.0

        if ([double]::TryParse(
            $value,
            [Globalization.NumberStyles]::Float,
            [Globalization.CultureInfo]::InvariantCulture,
            [ref]$number
        ) -and $number -gt 0) {
            return $number
        }

        Write-Host "Enter a valid number greater than zero." -ForegroundColor Yellow
    }
} #If you enter abc instead of numbers it will the message.

Clear-Host #clears previous terminal output.
Write-Host "=============================================="
Write-Host "       CAR ACCEPTABILITY PREDICTION"
Write-Host "=============================================="

$car = @{
    company = Read-Host "Enter company name"
    model = Read-Host "Enter car model"
    mileage = Read-Host "Enter mileage (km/l; display only)"
    engine = Read-Host "Enter engine type (e.g. V8)"
    capacity = Read-PositiveNumber "Engine capacity (cc)"
    horsepower = Read-PositiveNumber "Horsepower (hp)"
    speed = Read-PositiveNumber "Maximum speed (km/h)"
    acceleration = Read-PositiveNumber "0-100 km/h time (seconds)"
    fuel = Read-Host "Fuel type (Petrol, Diesel, Hybrid, etc.)"
    torque = Read-PositiveNumber "Torque (Nm)"
}

if ([string]::IsNullOrWhiteSpace($car.company) -or
    [string]::IsNullOrWhiteSpace($car.model) -or
    [string]::IsNullOrWhiteSpace($car.engine) -or
    [string]::IsNullOrWhiteSpace($car.fuel)) {
    throw "Company, model, engine and fuel type cannot be empty."
}#It checks whether the required text fields are empty or contain only spaces

$json = $car | ConvertTo-Json -Compress
$env:CAR_INPUT_JSON = $json
#Convert user input into JSON

Set-Location $project

$python310 = "C:\Users\M!\AppData\Local\Programs\Python\Python310\python.exe"

if (-not (Test-Path $python310)) {
    throw "Python 3.10 was not found at $python310"
}

$env:PYSPARK_PYTHON = $python310
$env:PYSPARK_DRIVER_PYTHON = $python310
Write-Host "`nStarting Spark. Please wait for the prediction..." -ForegroundColor Cyan
spark-submit .\car_prediction.py

Remove-Item Env:CAR_INPUT_JSON -ErrorAction SilentlyContinue
