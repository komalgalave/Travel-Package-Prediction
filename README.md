<<<<<<< HEAD
# 🌍 Travel Wellness Package Prediction System

A comprehensive Streamlit web application that predicts whether customers will purchase travel wellness packages using machine learning. The application includes exploratory data analysis (EDA), predictive modeling, and an interactive user interface.

## 📋 Features

### 1. **Home Page**
- Overview of the application
- Model performance comparison across different algorithms
- Visual comparison of accuracy scores

### 2. **EDA (Exploratory Data Analysis)**
The EDA section consists of three main analyses:

#### **Univariate Analysis**
- Age Distribution (histogram with KDE)
- Product Taken Distribution (count plot)
- Monthly Income Distribution
- City Tier Distribution

#### **Bivariate Analysis**
- Conversion Rate by Product Pitched
- Conversion Rate by Marital Status
- Monthly Income vs Purchase (box plot)
- Age Distribution vs Purchase (histogram)
- Conversion Rate by Occupation
- Conversion Rate by Designation

#### **Multivariate Analysis**
- Correlation heatmap (Designation, Product Pitched, Monthly Income)
- Conversion Rate by Age Groups (18-25, 26-35, 36-45, 46-60, 60+)

### 3. **Predictions**
- Interactive customer profile input
- Real-time purchase prediction
- Confidence score visualization
- Model accuracy comparison table
- Best performing model metrics

### 4. **Dataset**
- Dataset overview with key statistics
- View and sort dataset
- Statistical summaries
- Column information
- Download dataset as CSV

## 🎯 Target Variable

**ProdTaken**: Binary target variable indicating whether a customer will purchase the package
- 0 = Customer won't take the package
- 1 = Customer will take the package

## 🤖 Machine Learning Models

The application trains and compares the following models:

1. **Logistic Regression** - Linear classification model
2. **Decision Tree Classifier** - Tree-based classification
3. **Random Forest Classifier** - Ensemble method using multiple decision trees
4. **Support Vector Classifier (SVC)** - Support vector machine classifier
5. **K-Nearest Neighbors (KNN)** - Instance-based learning
6. **Bagging Classifier** - Bootstrap aggregation ensemble method

The model automatically selects the best performing model based on accuracy score on the test set.

## 📊 Input Features for Prediction

When making predictions, the following customer features are required:

- **Age**: Customer's age (18-100)
- **City Tier**: Urban tier classification (1, 2, or 3)
- **Duration of Pitch**: Length of sales pitch in minutes
- **Number of Person Visiting**: People in the customer group
- **Number of Followups**: Count of follow-up interactions
- **Preferred Property Star**: Preferred hotel/property rating (1-5 stars)
- **Gender**: Customer gender (0=Male, 1=Female)
- **Number of Trips**: Total trips taken by customer
- **Passport**: Whether customer has passport (0=No, 1=Yes)
- **Pitch Satisfaction Score**: Customer satisfaction with pitch (0-10)
- **Own Car**: Whether customer owns a car (0=No, 1=Yes)
- **Number of Children Visiting**: Number of children in group
- **Monthly Income**: Customer's monthly income

## 🚀 Installation

### Prerequisites
- Python 3.8 or higher
- pip (Python package manager)

### Step 1: Clone or Download the Project
```bash
cd c:\Users\DELL\Desktop\ml
```

### Step 2: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 3: Verify Installation
```bash
pip list
```

You should see:
- streamlit
- pandas
- numpy
- matplotlib
- seaborn
- scikit-learn
- joblib

## 📂 Project Structure

```
travel_prediction_app/
│
├── app.py                    # Main Streamlit application
├── model_helper.py           # ML model helper class
├── requirements.txt          # Python dependencies
├── README.md                 # This file
│
├── data/
│   ├── travel_dataset.csv    # Original dataset
│   ├── Traval_output.csv     # Cleaned and processed dataset
│   └── travel_data.csv       # Can be downloaded from app
│
├── notebooks/
│   ├── EDA for Tourism.ipynb # Exploratory Data Analysis notebook
│   └── ML_PRED.ipynb         # Machine Learning notebook
│
└── plots/
    ├── Product Pitched_plots.png      # Product conversion visualization
    ├── Marital Status_plots.png       # Marital status analysis
    ├── Income_plots.png               # Income analysis
    └── Age Distribution_plots.png     # Age distribution analysis
```

## ⚙️ How to Run

### Run the Streamlit App
```bash
streamlit run app.py
```

The application will start on `http://localhost:8501` by default.

### Command Line Options
```bash
# Run with custom port
streamlit run app.py --server.port 8080

# Run in development mode
streamlit run app.py --logger.level=debug

# Run headless (no browser)
streamlit run app.py --server.headless true
```

## 📈 Key Statistics from EDA

- **Global Conversion Rate**: ~6.81% of customers take the package
- **Highest Converting Product**: Basic package (~30% conversion)
- **Best Target Age Group**: Youth (18-25) with ~40% conversion
- **Key Factor**: Passport holders are 3x more likely to purchase
- **Best City Tier**: Tier 3 cities show higher conversion than Tier 1

## 🔧 Model Training Process

1. **Data Loading & Preprocessing**
   - Load the travel dataset
   - Handle missing values (median for numeric, mode for categorical)
   - Encode categorical variables

2. **Feature Engineering**
   - Select relevant features
   - Scale features using StandardScaler

3. **Train-Test Split**
   - 80% training data
   - 20% testing data
   - Random state: 0 (for reproducibility)

4. **Model Training**
   - Train 6 different algorithms
   - Evaluate each on test set
   - Calculate accuracy for each model

5. **Model Selection**
   - Choose the model with highest accuracy
   - Use selected model for predictions

## 💡 Usage Examples

### Example 1: Young Professional
- Age: 25
- City Tier: 1
- Duration of Pitch: 30 minutes
- Number of Person: 2
- Follow-ups: 2
- Property Star: 4
- Gender: 1 (Female)
- Number of Trips: 5
- Passport: 1 (Yes)
- Satisfaction Score: 8
- Own Car: 1 (Yes)
- Number of Children: 0
- Monthly Income: 75000

**Expected**: Likely to purchase (high confidence due to young age, passport, good income, satisfied)

### Example 2: Casual Traveler
- Age: 45
- City Tier: 2
- Duration of Pitch: 15 minutes
- Number of Person: 4
- Follow-ups: 0
- Property Star: 2
- Gender: 0 (Male)
- Number of Trips: 1
- Passport: 0 (No)
- Satisfaction Score: 5
- Own Car: 0 (No)
- Number of Children: 2
- Monthly Income: 40000

**Expected**: Less likely to purchase (older age, no passport, limited interest)

## 📊 Performance Metrics

The application displays:
- **Accuracy Score**: Percentage of correct predictions
- **Precision**: Accuracy of positive predictions
- **Recall**: Coverage of actual positive cases
- **F1-Score**: Harmonic mean of precision and recall
- **Confusion Matrix**: True/False positives and negatives

## 🛠️ Troubleshooting

### Issue: "Module not found" error
**Solution**: Ensure all packages are installed:
```bash
pip install -r requirements.txt
```

### Issue: Port already in use
**Solution**: Run on a different port:
```bash
streamlit run app.py --server.port 8888
```

### Issue: Data file not found
**Solution**: Ensure `Traval_output.csv` is in the same directory as `app.py`

### Issue: Slow performance
**Solution**: 
- Reduce the number of rows displayed
- Clear browser cache
- Restart the streamlit app

## 📝 Data Dictionary

| Column | Type | Description |
|--------|------|-------------|
| Age | Integer | Customer's age in years |
| Gender | Integer | 0=Male, 1=Female |
| MaritalStatus | Integer | Marital status (encoded) |
| CityTier | Integer | 1 (Metropolitan), 2 (Urban), 3 (Tier-II City) |
| Occupation | Integer | Customer's occupation (encoded) |
| DurationOfPitch | Integer | Duration of sales pitch in minutes |
| Designation | Integer | Job designation (encoded) |
| MonthlyIncome | Float | Monthly income in currency units |
| PreferredPropertyStar | Integer | Preferred hotel star rating (1-5) |
| NumberOfPersonVisiting | Integer | Number of people in the group |
| NumberOfFollowups | Integer | Number of follow-up contacts |
| ProductPitched | String | Type of package pitched |
| PitchSatisfactionScore | Integer | Customer's satisfaction score (0-10) |
| NumberOfTrips | Integer | Previous number of trips taken |
| Passport | Integer | 0=No passport, 1=Has passport |
| OwnCar | Integer | 0=No, 1=Yes |
| NumberOfChildrenVisiting | Integer | Number of children in group |
| TypeofContact | Integer | Type of contact method (encoded) |
| ProdTaken | Integer | **Target**: 0=No purchase, 1=Purchased |

## 🔐 Security Notes

- Input validation is performed on all customer inputs
- No sensitive data is stored or transmitted
- Model predictions are based on anonymized features

## 📚 Dependencies

- **Streamlit**: Web app framework
- **Pandas**: Data manipulation and analysis
- **NumPy**: Numerical computing
- **Matplotlib**: Data visualization
- **Seaborn**: Statistical data visualization
- **Scikit-learn**: Machine learning algorithms
- **Joblib**: Model persistence and parallel computing

## 🤝 Contributing

To improve this application:
1. Test new features locally
2. Add more visualization options
3. Implement additional ML models
4. Improve data preprocessing

## 📄 License

This project is created for educational and business purposes.

## 📞 Support

For issues or questions:
1. Check the troubleshooting section
2. Verify all dependencies are installed
3. Ensure data files are in the correct location
4. Review the console output for error messages

## 🎓 Learning Outcomes

This project demonstrates:
- ✅ Exploratory Data Analysis (EDA)
- ✅ Data Preprocessing and Cleaning
- ✅ Feature Engineering and Selection
- ✅ Machine Learning Model Training
- ✅ Model Evaluation and Comparison
- ✅ Web Application Development with Streamlit
- ✅ Interactive Data Visualization
- ✅ Customer Prediction System

## 📅 Version History

**Version 1.0** (February 2026)
- Initial release with 6 ML models
- Complete EDA visualization
- Interactive prediction interface
- Dataset browser

---

**Happy Predicting! 🚀**
=======
# Welcome-to-the-Travel-Wellness-Package-Prediction-System
Travel Wellness Package Prediction System is a machine learning-based solution that predicts customer preferences for wellness-focused travel packages. It analyzes demographics, travel history, and wellness interests to deliver personalized recommendations, optimize marketing, and boost customer engagement.
>>>>>>> 53a72929be7101de2fdfba7c8ece62a52aa738f0
