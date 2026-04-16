# Vehicle Service Recommendation System

## Introduction

The Vehicle Service Recommendation System is an intelligent API-based solution designed to provide personalized service and parts recommendations for vehicles. By leveraging machine learning techniques, including collaborative and content-based filtering, the system offers tailored suggestions based on vehicle characteristics and service history.

## Features

- Personalized recommendations for vehicle services (updated sub-categories)
- Customized suggestions for vehicle parts (FOCO parts sub-category components)
- Hybrid recommendation system combining collaborative and content-based filtering
- Integration with Google BigQuery for efficient data management
- FastAPI-based RESTful API for quick and easy access to recommendations
- Logging system for detailed recommendation insights and debugging

## System Architecture

The system consists of two main components:

1. **Data Processing and Model Building**: Handled in `utils.py`
2. **API Server**: Implemented in `main.py` using FastAPI

Data is sourced from Google BigQuery and processed on application startup to ensure quick response times for API calls.

## Prerequisites

- Python 3.10+
- Google Cloud account with BigQuery enabled
- Service account key with BigQuery access

## Configuration

1. Place your Google Cloud service account key file (JSON) in the project root and name it `sa-ml-reco-system.json`.

2. Create a .env file and declare JSON file name GOOGLE_CREDENTIALS_JSON= add_json_filename_here

3. Update the BigQuery query in `main.py` if your table structure differs from the provided example.

### Endpoints

#### POST /recommendations

Get recommendations for a specific vehicle.

Request body:
```json
{
  "veg_make": "string",
  "veg_model": "string",
  "veg_reg_no": "string",
  "odo_meter": 0,
  "fuel_type": "string",
  "vehicle_age_months": 0,
  "vehicle_transmission_type": "string"
}
```

Response:
```json
{
  "updated_sub_category_recommendations": ["category1", "category2", ...],
  "foco_parts_sub_category_component_recommendations": ["component1", "component2", ...]
}
```

## Data Processing

Data processing occurs in the following steps:

1. Load data from BigQuery
2. Preprocess and clean the data
3. Create user-item matrices for collaborative filtering
4. Calculate item similarities
5. Create content features for content-based filtering

This process is performed once at application startup to ensure quick API responses.

## Recommendation Algorithm

The system uses a hybrid approach combining:

1. **Collaborative Filtering**: Recommends items based on similar vehicles' service history.
2. **Content-Based Filtering**: Recommends items based on vehicle attributes.

The results are combined and filtered based on recent service history and odometer readings to provide relevant recommendations.

## Performance Considerations

- Data is loaded and processed once at startup to minimize latency during API calls.
- Recommendations are generated on-the-fly for each request to ensure up-to-date results.
- The system uses efficient matrix operations and similarity calculations to speed up recommendation generation.

## Logging

The system uses Python's built-in `logging` module to record important events and debug information. Logs include:

- Application startup and data loading process
- Detailed recommendations with scores (for debugging and analysis)
- Any errors or exceptions that occur during the recommendation process

Logs are printed to the console by default. For production use, consider configuring log file output or integrating with a centralized logging system.

