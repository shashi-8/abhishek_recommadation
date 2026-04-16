from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
import warnings
warnings.filterwarnings("ignore")
from pydantic import BaseModel
from google.cloud import bigquery
import os
import logging
from utils import (
    load_and_preprocess_data,
    create_user_item_matrices,
    calculate_item_similarities,
    create_content_features,
    get_recommendations
)
import numpy as np
from dotenv import load_dotenv
load_dotenv()

app = FastAPI()

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Global variables to store preprocessed data
df = None
updated_sub_category_matrix = None
updated_sub_category_similarity = None
foco_parts_matrix = None
foco_parts_similarity = None
content_features = None
tfidf = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Loads and preprocesses data from BigQuery when the FastAPI app starts.
    This ensures that data is only loaded once and is ready for use in recommendations.
    """
    global df, updated_sub_category_matrix, updated_sub_category_similarity, foco_parts_matrix, foco_parts_similarity, content_features, tfidf

    # Set up BigQuery client
    os.environ['GOOGLE_APPLICATION_CREDENTIALS'] = os.getenv('GOOGLE_CREDENTIALS_JSON')
    client = bigquery.Client()

    # Load data from BigQuery
    query = """
        SELECT
            veg_make,
            veg_model,
            veg_reg_no,
            delivery_date,
            odo_meter,
            fuel_type,
            foco_parts_sub_category_component,
            vehicle_age_months,
            vehicle_transmission_type,
            updated_sub_category
    FROM
        `tvs-telematics-dev.Recommendation_New.DW_Updated`
        where vehicle_age_months is not null
"""
    query_job = client.query(query, location="asia-south1")
    results = query_job.result()
    df = results.to_dataframe()

    logger.info(f"Number of rows fetched from BigQuery: {len(df)}")
    if df.empty:
        logger.error("No data fetched from BigQuery. Please check the query or the dataset.")
        raise HTTPException(status_code=500, detail="No data fetched from BigQuery.")

    df = load_and_preprocess_data(df)
    logger.info(f"Data after preprocessing: {df.shape}")
    if df.empty:
        logger.error("Data preprocessing resulted in an empty DataFrame.")
        raise HTTPException(status_code=500, detail="Data preprocessing resulted in an empty DataFrame.")

    updated_sub_category_matrix, foco_parts_matrix = create_user_item_matrices(df)
    logger.info(f"Updated sub-category matrix shape: {updated_sub_category_matrix.shape}")
    logger.info(f"FOCO parts matrix shape: {foco_parts_matrix.shape}")
    if updated_sub_category_matrix.size == 0 or foco_parts_matrix.size == 0:
        logger.error("User-item matrices are empty.")
        raise HTTPException(status_code=500, detail="User-item matrices are empty.")

    updated_sub_category_similarity, foco_parts_similarity = calculate_item_similarities(updated_sub_category_matrix, foco_parts_matrix)
    logger.info(f"Updated sub-category similarity matrix shape: {updated_sub_category_similarity.shape}")
    logger.info(f"FOCO parts similarity matrix shape: {foco_parts_similarity.shape}")
    if updated_sub_category_similarity.size == 0 or foco_parts_similarity.size == 0:
        logger.error("Similarity matrices are empty.")
        raise HTTPException(status_code=500, detail="Similarity matrices are empty.")

    content_features, tfidf = create_content_features(df)
    logger.info("Data loaded and preprocessed successfully")
    
    yield
    logger.info("Application shutdown") # Add any shutdown logic here

app = FastAPI(lifespan=lifespan)

class Vehicle(BaseModel):
    """
    Pydantic model for vehicle data input.
    """
    veg_make: str
    veg_model: str
    veg_reg_no: str
    odo_meter: int
    fuel_type: str
    vehicle_age_months: int
    vehicle_transmission_type: str

@app.post("/recommendations")
async def get_vehicle_recommendations(vehicle: Vehicle):
    """
    Endpoint to get recommendations for a given vehicle.

    Args:
        vehicle (Vehicle): The vehicle data for which recommendations are requested.

    Returns:
        dict: A dictionary containing recommendations for updated sub-categories and FOCO parts.

    Raises:
        HTTPException: If there's an error in processing the request.
    """
    logger.info("Received request for vehicle")
    try:
        recommendations = get_recommendations(
            vehicle.model_dump(),
            df,
            updated_sub_category_matrix,
            updated_sub_category_similarity,
            foco_parts_matrix,
            foco_parts_similarity,
            content_features,
            tfidf,
            logger
        )

        # Log recommendations with scores
        logger.info(f"Recommendations for vehicle {vehicle.veg_reg_no}:")
        for category, recs in recommendations.items():
            logger.info(f"{category}:")
            for item, scores in recs:
                logger.info(f"  {item}: CF Score: {scores['cf_score']:.4f}, CB Score: {scores['cb_score']:.4f}")

        # Prepare output without scores
        output = {
            "updated_sub_category_recommendations": [item for item, _ in recommendations["updated_sub_category_recommendations"]],
            "foco_parts_sub_category_component_recommendations": [item for item, _ in recommendations["foco_parts_sub_category_component_recommendations"]],
            "combined_recommendations": [
                item for item, _ in recommendations["combined_recommendations"]
            ]
        }

        return output
    except Exception as e:
        logger.error(f"Error generating recommendations: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))
