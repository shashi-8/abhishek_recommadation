import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer
from datetime import datetime
import pytz

def load_and_preprocess_data(df):
    """Load and preprocess the input DataFrame.

    Args:
        df (pd.DataFrame): Input DataFrame containing vehicle service data.

    Returns:
        pd.DataFrame: Preprocessed DataFrame with encoded categorical variables.
    """
    local_tz = pytz.timezone('Asia/Kolkata')
    delivery_date = pd.to_datetime(df['delivery_date'])
    if delivery_date.dt.tz is not None:
        df['delivery_date'] = delivery_date.dt.tz_convert(local_tz)
    else:
        df['delivery_date'] = delivery_date.dt.tz_localize(local_tz)
    df['updated_sub_category'] = df['updated_sub_category'].replace('Package ', 'Package')
    
    # Fill null values with default values
    for col in df.columns:
        if df[col].dtype == 'object':
            df[col] = df[col].fillna('Unknown')
        elif df[col].dtype in ['int64', 'float64']:
            df[col] = df[col].fillna(0)

    df = df.drop_duplicates()
    
    le = LabelEncoder()
    for col in ['veg_make', 'veg_model', 'fuel_type', 'updated_sub_category', 'foco_parts_sub_category_component', 'vehicle_transmission_type']:
        df[f'{col}_encoded'] = le.fit_transform(df[col])
    
    return df

def create_user_item_matrices(df):
    """Create user-item matrices for updated sub-categories and FOCO parts.

    Args:
        df (pd.DataFrame): Input DataFrame containing vehicle service data.

    Returns:
        tuple: Two pivot tables representing user-item matrices for updated sub-categories and FOCO parts.
    """
    updated_sub_category_matrix = pd.pivot_table(df, values='odo_meter', index=['veg_reg_no', 'veg_model'], 
                                                 columns='updated_sub_category', aggfunc='count', fill_value=0)
    foco_parts_matrix = pd.pivot_table(df, values='odo_meter', index=['veg_reg_no', 'veg_model'], 
                                       columns='foco_parts_sub_category_component', aggfunc='count', fill_value=0)
    return updated_sub_category_matrix, foco_parts_matrix

def calculate_item_similarities(updated_sub_category_matrix, foco_parts_matrix):
    """Calculate item-item similarities for updated sub-categories and FOCO parts.

    Args:
        updated_sub_category_matrix (pd.DataFrame): User-item matrix for updated sub-categories.
        foco_parts_matrix (pd.DataFrame): User-item matrix for FOCO parts.

    Returns:
        tuple: Two numpy arrays representing item-item similarity matrices.
    """
    updated_sub_category_similarity = cosine_similarity(updated_sub_category_matrix.T)
    foco_parts_similarity = cosine_similarity(foco_parts_matrix.T)
    return updated_sub_category_similarity, foco_parts_similarity

def create_content_features(df):
    """Create content features for content-based filtering.

    Args:
        df (pd.DataFrame): Input DataFrame containing vehicle service data.

    Returns:
        tuple: TF-IDF matrix of content features and the TF-IDF vectorizer.
    """
    df['content_features'] = (df['veg_make'] + ' ' + df['veg_model'] + ' ' + df['fuel_type'] + ' ' + 
                              df['vehicle_age_months'].astype(str) + ' ' + df['vehicle_transmission_type'] + ' ' + 
                              df['odo_meter'].astype(str))
    tfidf = TfidfVectorizer()
    content_features = tfidf.fit_transform(df['content_features'])
    return content_features, tfidf

def normalize_scores(scores):
    """Normalize scores to a range between 0 and 1.

    Args:
        scores (np.array): Array of scores to be normalized.

    Returns:
        np.array: Normalized scores.
    """
    min_score = np.min(scores)
    max_score = np.max(scores)
    if min_score == max_score:
        return np.array([1.0] * len(scores))
    return (scores - min_score) / (max_score - min_score)

def get_collaborative_recommendations(user_item_matrix, item_similarity, veg_reg_no, veg_model, top_n=10):
    """Get collaborative filtering recommendations for a vehicle.

    Args:
        user_item_matrix (pd.DataFrame): User-item matrix.
        item_similarity (np.array): Item-item similarity matrix.
        veg_reg_no (str): Vehicle registration number.
        veg_model (str): Vehicle model.
        top_n (int, optional): Number of top recommendations to return. Defaults to 10.

    Returns:
        list: List of tuples containing item names and their scores.
    """
    if user_item_matrix.empty:
        return []
    if (veg_reg_no, veg_model) in user_item_matrix.index:
        model_vector = user_item_matrix.loc[(veg_reg_no, veg_model)]
        cf_scores = item_similarity.dot(model_vector)
        normalized_scores = normalize_scores(cf_scores)
        top_indices = normalized_scores.argsort()[::-1][:top_n]
        return list(zip(user_item_matrix.columns[top_indices], normalized_scores[top_indices]))
    else:
        return []

def get_content_based_recommendations(df, content_features, tfidf, veg_make, veg_model, fuel_type, odo_meter, vehicle_age_months, transmission_type, category_column, top_n=10):
    """Get content-based recommendations for a vehicle.

    Args:
        df (pd.DataFrame): Preprocessed DataFrame containing vehicle service data.
        content_features (scipy.sparse.csr_matrix): TF-IDF matrix of content features.
        tfidf (TfidfVectorizer): Fitted TF-IDF vectorizer.
        veg_make (str): Vehicle make.
        veg_model (str): Vehicle model.
        fuel_type (str): Fuel type.
        odo_meter (int): Odometer reading.
        vehicle_age_months (int): Vehicle age in months.
        transmission_type (str): Vehicle transmission type.
        category_column (str): Name of the column to use for recommendations.
        top_n (int, optional): Number of top recommendations to return. Defaults to 10.

    Returns:
        list: List of tuples containing item names and their scores.
    """
    query_features = tfidf.transform([f"{veg_make} {veg_model} {fuel_type} {vehicle_age_months} {transmission_type} {odo_meter}"])
    cb_scores = cosine_similarity(query_features, content_features).flatten()
    normalized_scores = normalize_scores(cb_scores)
    top_indices = normalized_scores.argsort()[::-1][:top_n]
    return list(zip(df[category_column].iloc[top_indices], normalized_scores[top_indices]))

def combine_recommendations_with_scores(cf_rec, cb_rec, n):
    """Combine collaborative filtering and content-based recommendations with their scores.

    Args:
        cf_rec (list): List of collaborative filtering recommendations.
        cb_rec (list): List of content-based recommendations.
        n (int): Number of combined recommendations to return.

    Returns:
        list: Combined list of recommendations with their scores.
    """
    combined = []
    cf_index, cb_index = 0, 0
    while len(combined) < n and (cf_index < len(cf_rec) or cb_index < len(cb_rec)):
        if cf_index < len(cf_rec):
            item, cf_score = cf_rec[cf_index]
            if item not in [x[0] for x in combined]:
                combined.append((item, {'cf_score': cf_score, 'cb_score': 0}))
            cf_index += 1
        if len(combined) < n and cb_index < len(cb_rec):
            item, cb_score = cb_rec[cb_index]
            existing = next((x for x in combined if x[0] == item), None)
            if existing:
                existing[1]['cb_score'] = cb_score
            else:
                combined.append((item, {'cf_score': 0, 'cb_score': cb_score}))
            cb_index += 1
    return combined

ODOMETER_RANGES = [
    (0, 10000),
    (10000, 20000),
    (20000, 30000),
    (30000, 40000),
    (40000, 50000),
    (50000, 60000),
    (60000, 70000),
    (70000, 80000),
    (80000, 90000),
    (90000, 100000)
]

EXCLUDED_SERVICES = {
    (0, 10000): {
        'updated_sub_category': ['CLUTCH KIT', 'STRUT', 'TYRE'],
        'foco_parts_sub_category_component': ['BEARING', 'WHEEL BEARING - REAR', 'WHEEL BEARING - FRONT']
    },
    (10000, 20000): {
        'updated_sub_category': ['CONTROL ARM', 'WHEEL CYLINDER', 'Package'],
        'foco_parts_sub_category_component': ['WHEEL BEARING', 'BATTERY', 'BEARING - TENSIONER']
    },
    (20000, 30000): {
        'updated_sub_category': ['BALL JOINT', 'STEERING BOX/RACK', 'BRAKE DISC'],
        'foco_parts_sub_category_component': ['BEARING - STRUT', 'CONNECTING ROD BEARING', 'BEARING - CRANK LOWER']
    },
    (30000, 40000): {
        'updated_sub_category': ['REAR SUSPENSION', 'SUSPENSION CHILD PART', 'LINKS AND BUSHES'],
        'foco_parts_sub_category_component': ['BEARING - CRANK UPPER', 'BALL BEARING', 'FLYWHEEL BEARING','BEARING']
    },
    (40000, 50000): {
        'updated_sub_category': ['BATTERY', 'BRAKE PAD', 'RIMS AND ALLOYS'],
        'foco_parts_sub_category_component': ['BEARING', 'WHEEL BEARING - REAR', 'WHEEL BEARING - FRONT']
    },
    (50000, 60000): {
        'updated_sub_category': ['BULBS', 'COOLANT', 'WIPER BLADE'],
        'foco_parts_sub_category_component': ['WHEEL BEARING', 'BATTERY', 'BEARING - TENSIONER']
    },
    (60000, 70000): {
        'updated_sub_category': ['CABIN FILTER', 'CLUTCH CABLE', 'SHOCK ABSORBER'],
        'foco_parts_sub_category_component': ['BEARING - STRUT', 'CONNECTING ROD BEARING', 'BEARING - CRANK LOWER']
    },
    (70000, 80000): {
        'updated_sub_category': ['CALIPER PINS & ASSY', 'SENSOR', 'SUBFRAME'],
        'foco_parts_sub_category_component': ['BEARING - CRANK UPPER', 'BALL BEARING', 'FLYWHEEL BEARING']
    },
    (80000, 90000): {
        'updated_sub_category': ['WIRING HARNESS', 'SWITCHES', 'BRAKE FLUID'],
        'foco_parts_sub_category_component': ['BEARING', 'WHEEL BEARING - REAR', 'WHEEL BEARING - FRONT']
    },
    (90000, 100000): {
        'updated_sub_category': ['INLET AND EXHAUST SYSTEM', 'HORN', 'ENGINE COOLING'],
        'foco_parts_sub_category_component': ['WHEEL BEARING', 'BATTERY', 'BEARING - TENSIONER']
    }
}

def get_recommendations(vehicle, df, updated_sub_category_matrix, updated_sub_category_similarity, 
                        foco_parts_matrix, foco_parts_similarity, content_features, tfidf, logger, top_n=10):
    """Get combined recommendations for a vehicle.

    Args:
        vehicle (dict): Dictionary containing vehicle information.
        df (pd.DataFrame): Preprocessed DataFrame containing vehicle service data.
        updated_sub_category_matrix (pd.DataFrame): User-item matrix for updated sub-categories.
        updated_sub_category_similarity (np.array): Item-item similarity matrix for updated sub-categories.
        foco_parts_matrix (pd.DataFrame): User-item matrix for FOCO parts.
        foco_parts_similarity (np.array): Item-item similarity matrix for FOCO parts.
        content_features (scipy.sparse.csr_matrix): TF-IDF matrix of content features.
        tfidf (TfidfVectorizer): Fitted TF-IDF vectorizer.
        top_n (int, optional): Number of top recommendations to return. Defaults to 10.

    Returns:
        dict: Dictionary containing recommendations for updated sub-categories and FOCO parts.
    """
    logger.info(f"Generating recommendations for vehicle: {vehicle['veg_reg_no']}")
    cf_updated_sub_category = get_collaborative_recommendations(updated_sub_category_matrix, updated_sub_category_similarity, 
                                                                vehicle['veg_reg_no'], vehicle['veg_model'], top_n=top_n * 2)
    cb_updated_sub_category = get_content_based_recommendations(df, content_features, tfidf, 
                                                                vehicle['veg_make'], vehicle['veg_model'], 
                                                                vehicle['fuel_type'], vehicle['odo_meter'], 
                                                                vehicle['vehicle_age_months'], 
                                                                vehicle['vehicle_transmission_type'],
                                                                'updated_sub_category', top_n=top_n * 2)
    
    cf_foco_parts = get_collaborative_recommendations(foco_parts_matrix, foco_parts_similarity, 
                                                      vehicle['veg_reg_no'], vehicle['veg_model'], top_n=top_n * 2)
    cb_foco_parts = get_content_based_recommendations(df, content_features, tfidf, 
                                                      vehicle['veg_make'], vehicle['veg_model'], 
                                                      vehicle['fuel_type'], vehicle['odo_meter'], 
                                                      vehicle['vehicle_age_months'], 
                                                      vehicle['vehicle_transmission_type'],
                                                      'foco_parts_sub_category_component', top_n=top_n * 2)
    
    combined_updated_sub_category = combine_recommendations_with_scores(cf_updated_sub_category, cb_updated_sub_category, top_n * 2)
    combined_foco_parts = combine_recommendations_with_scores(cf_foco_parts, cb_foco_parts, top_n * 2)
    
    last_service_df = df[df['veg_reg_no'] == vehicle['veg_reg_no']].sort_values('delivery_date', ascending=False)
    if last_service_df.empty:
        logger.error(f"No service history found for vehicle: {vehicle['veg_reg_no']}")
        raise ValueError(f"No service history found for vehicle: {vehicle['veg_reg_no']}")
    last_service = last_service_df.iloc[0]      
    last_odo_meter = last_service['odo_meter']
    odo_difference = vehicle['odo_meter'] - last_odo_meter

    current_range = next((r for r in ODOMETER_RANGES if r[0] <= odo_difference < r[1]), None)

    local_tz = pytz.timezone('Asia/Kolkata')
    current_date = datetime.now(local_tz)
    filtered_updated_sub_category = []
    filtered_foco_parts = []
    
    for service, scores in combined_updated_sub_category:
        service_history = df[(df['veg_reg_no'] == vehicle['veg_reg_no']) & (df['updated_sub_category'] == service)]
        date_check = service_history.empty or (current_date - service_history['delivery_date'].max()).days > 45
        odometer_check = current_range is None or service not in EXCLUDED_SERVICES[current_range]['updated_sub_category']
        
        if date_check and odometer_check:
            filtered_updated_sub_category.append((service, scores))
            if len(filtered_updated_sub_category) == top_n:
                break
    
    for part, scores in combined_foco_parts:
        part_history = df[(df['veg_reg_no'] == vehicle['veg_reg_no']) & (df['foco_parts_sub_category_component'] == part)]
        date_check = part_history.empty or (current_date - part_history['delivery_date'].max()).days > 45   
        odometer_check = current_range is None or part not in EXCLUDED_SERVICES[current_range]['foco_parts_sub_category_component']
        
        if date_check and odometer_check:
            filtered_foco_parts.append((part, scores))
            if len(filtered_foco_parts) == top_n:
                break
    
    return {
        "updated_sub_category_recommendations": filtered_updated_sub_category[:top_n],
        "foco_parts_sub_category_component_recommendations": filtered_foco_parts[:top_n],
        "combined_recommendations": (
            filtered_updated_sub_category[:top_n] + filtered_foco_parts[:top_n]
        )
    }
