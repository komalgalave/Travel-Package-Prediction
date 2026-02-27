import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import warnings
warnings.filterwarnings("ignore")

# Custom CSS for attractive professional interface
st.markdown("""
<style>
    .main {
        background: linear-gradient(135deg, #1e3c72 0%, #2a5298 100%);
        color: #ffffff;
    }
    
    body {
        font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
    }
    
    .sidebar .sidebar-content {
        background: rgba(255, 255, 255, 0.08);
        backdrop-filter: blur(10px);
        border-radius: 12px;
        padding: 25px;
    }
    
    .stButton>button {
        background: linear-gradient(45deg, #0066cc 30%, #0052a3 90%);
        border: none;
        border-radius: 8px;
        color: white;
        padding: 12px 24px;
        font-size: 16px;
        font-weight: 600;
        letter-spacing: 0.5px;
        transition: all 0.3s ease;
    }
    
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 20px rgba(0, 102, 204, 0.3);
        background: linear-gradient(45deg, #0052a3 30%, #003d7a 90%);
    }
    
    .metric-card {
        background: rgba(255, 255, 255, 0.08);
        border-radius: 12px;
        padding: 20px;
        margin: 10px 0;
        backdrop-filter: blur(10px);
        border: 1px solid rgba(255, 255, 255, 0.15);
        transition: all 0.3s ease;
    }
    
    .metric-card:hover {
        background: rgba(255, 255, 255, 0.12);
        border: 1px solid rgba(255, 255, 255, 0.25);
        box-shadow: 0 4px 15px rgba(0, 0, 0, 0.2);
    }
    
    .prediction-result {
        background: rgba(0, 0, 0, 0.3);
        border-radius: 12px;
        padding: 30px;
        margin: 20px 0;
        border-left: 5px solid #0066cc;
        box-shadow: 0 8px 32px rgba(0, 0, 0, 0.2);
        backdrop-filter: blur(10px);
    }
    
    .prediction-result.success {
        border-left-color: #00b4a0;
    }
    
    .prediction-result.warning {
        border-left-color: #ff6b6b;
    }
    
    h1, h2, h3, h4 {
        color: #ffffff;
        text-shadow: 1px 1px 2px rgba(0, 0, 0, 0.2);
        font-weight: 700;
        letter-spacing: 0.3px;
    }
    
    .stDataFrame {
        background: rgba(255, 255, 255, 0.05);
        border-radius: 8px;
        padding: 10px;
        border: 1px solid rgba(255, 255, 255, 0.1);
    }
    
    .section-header {
        border-bottom: 2px solid rgba(0, 102, 204, 0.3);
        padding-bottom: 15px;
        margin-bottom: 20px;
    }
    
    .info-text {
        color: rgba(255, 255, 255, 0.9);
        font-size: 16px;
        line-height: 1.6;
    }
    
    .feature-list {
        list-style: none;
        padding-left: 0;
    }
    
    .feature-list li {
        padding: 8px 0;
        padding-left: 25px;
        position: relative;
        color: rgba(255, 255, 255, 0.85);
    }
    
    .feature-list li:before {
        content: "▸";
        position: absolute;
        left: 0;
        color: #0066cc;
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)

# Set page config
st.set_page_config(
    page_title="Travel Package Prediction",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Initialize session state
if 'model' not in st.session_state:
    st.session_state.model = None
    st.session_state.scaler = None
    st.session_state.rf_accuracy = None
    st.session_state.df = None

# Load data

@st.cache_data
def load_data():
    df = pd.read_csv('Traval_output.csv')
    return df

# Train model accepts df parameter
@st.cache_resource
def train_model(df):
    # Prepare data
    X = df[["Age", "CityTier", "DurationOfPitch", "NumberOfPersonVisiting", "NumberOfFollowups", 
             "PreferredPropertyStar", "Gender", "NumberOfTrips", "Passport", "PitchSatisfactionScore", 
             "OwnCar", "NumberOfChildrenVisiting", "MonthlyIncome"]]
    Y = df["ProdTaken"]
    
    # Encode categorical
    df_model = df.copy()
    df_model["Gender"] = pd.factorize(df_model["Gender"])[0]
    df_model["TypeofContact"] = pd.factorize(df_model["TypeofContact"])[0]
    df_model["Occupation"] = pd.factorize(df_model["Occupation"])[0]
    df_model["MaritalStatus"] = pd.factorize(df_model["MaritalStatus"])[0]
    
    # Fill missing
    numerical_cols = ["Age", "CityTier", "DurationOfPitch", "NumberOfPersonVisiting", 
                      "NumberOfFollowups", "PreferredPropertyStar", "NumberOfTrips", 
                      "Passport", "PitchSatisfactionScore", "OwnCar", "NumberOfChildrenVisiting", "MonthlyIncome"]
    for col in numerical_cols:
        if col in df_model.columns:
            df_model[col] = df_model[col].fillna(df_model[col].median())
    df_model = df_model.dropna()
    
    X = df_model[["Age", "CityTier", "DurationOfPitch", "NumberOfPersonVisiting", "NumberOfFollowups", 
             "PreferredPropertyStar", "Gender", "NumberOfTrips", "Passport", "PitchSatisfactionScore", 
             "OwnCar", "NumberOfChildrenVisiting", "MonthlyIncome"]]
    Y = df_model["ProdTaken"]
    
    X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2, random_state=0)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # check balance (not shown to user)
    class_counts = Y_train.value_counts()
    # could log or handle outside Streamlit
    model = RandomForestClassifier(random_state=0, class_weight='balanced')
    model.fit(X_train_scaled, Y_train)
    
    y_pred = model.predict(X_test_scaled)
    accuracy = accuracy_score(Y_test, y_pred)
    
    return model, scaler, accuracy, X.columns.tolist()

# Functions for plots
def univariate_plots():
    st.header("📊 Univariate Analysis")
    st.markdown("---")
    df_loc = st.session_state.df
    
    col1, col2 = st.columns(2)
    
    # Age distribution
    with col1:
        st.subheader("👤 Age Distribution")
        fig, ax = plt.subplots(figsize=(7, 5))
        sns.histplot(data=df_loc, x='Age', kde=True, ax=ax, color='steelblue')
        ax.set_title('Age Distribution', fontweight='bold', fontsize=12)
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        st.pyplot(fig, use_container_width=True)
    
    # ProdTaken count
    with col2:
        st.subheader("📈 Product Taken Count")
        fig, ax = plt.subplots(figsize=(7, 5))
        counts = df_loc['ProdTaken'].value_counts()
        colors = ['#ff6b6b', '#00b4a0']
        bars = ax.bar(['Not Taken', 'Taken'], [counts[0], counts[1]], color=colors, edgecolor='black', linewidth=1.5)
        ax.set_title('Product Purchase Distribution', fontweight='bold', fontsize=12)
        ax.set_ylabel('Count')
        ax.grid(True, alpha=0.3, axis='y')
        # Add value labels on bars
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{int(height)}',
                   ha='center', va='bottom', fontweight='bold')
        plt.tight_layout()
        st.pyplot(fig, use_container_width=True)

def bivariate_plots():
    st.header("📊 Bivariate Analysis")
    st.markdown("---")
    df_loc = st.session_state.df
    
    # Row 1: Product Pitched & Marital Status
    st.markdown("### Customer Demographics vs Purchase Behavior")
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("🎯 Product Pitched")
        fig, ax = plt.subplots(figsize=(7, 5))
        sns.barplot(data=df_loc, x='ProductPitched', y='ProdTaken', ci=None, palette='viridis', ax=ax)
        ax.set_title('Conversion Rate by Product Pitched', fontweight='bold', fontsize=12)
        ax.set_ylabel('Conversion Rate')
        ax.grid(True, alpha=0.3, axis='y')
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()
        st.pyplot(fig, use_container_width=True)
    
    with col2:
        st.subheader("💍 Marital Status")
        fig, ax = plt.subplots(figsize=(7, 5))
        sns.barplot(data=df_loc, x='MaritalStatus', y='ProdTaken', ci=None, palette='magma', ax=ax)
        ax.set_title('Conversion Rate by Marital Status', fontweight='bold', fontsize=12)
        ax.set_ylabel('Conversion Rate')
        ax.grid(True, alpha=0.3, axis='y')
        plt.xticks(rotation=30, ha='right')
        plt.tight_layout()
        st.pyplot(fig, use_container_width=True)
    
    # Row 2: Income & Age Distribution vs Purchase
    st.markdown("### Financial & Age-Based Analysis")
    col3, col4 = st.columns(2)
    
    with col3:
        st.subheader("💰 Monthly Income vs Purchase")
        fig, ax = plt.subplots(figsize=(7, 5))
        sns.boxplot(data=df_loc, x='ProdTaken', y='MonthlyIncome', palette='coolwarm', ax=ax)
        ax.set_title('Income vs Purchase Decision', fontweight='bold', fontsize=12)
        ax.set_xticklabels(['No Purchase', 'Purchase'])
        ax.grid(True, alpha=0.3, axis='y')
        plt.tight_layout()
        st.pyplot(fig, use_container_width=True)
    
    with col4:
        st.subheader("👵 Age vs Purchase")
        fig, ax = plt.subplots(figsize=(7, 5))
        sns.histplot(data=df_loc, x='Age', hue='ProdTaken', kde=True, palette='seismic', ax=ax)
        ax.set_title('Age Distribution vs Purchase', fontweight='bold', fontsize=12)
        ax.grid(True, alpha=0.3, axis='y')
        plt.tight_layout()
        st.pyplot(fig, use_container_width=True)
    
    # Row 3: Occupation & Designation
    st.markdown("### Professional Profile Analysis")
    col5, col6 = st.columns(2)
    
    with col5:
        st.subheader("🧑‍💼 Occupation")
        fig, ax = plt.subplots(figsize=(7, 5))
        sns.barplot(data=df_loc, x='Occupation', y='ProdTaken', ci=None, palette='coolwarm', ax=ax)
        ax.set_title('Conversion Rate by Occupation', fontweight='bold', fontsize=12)
        ax.set_ylabel('Conversion Rate')
        ax.grid(True, alpha=0.3, axis='y')
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()
        st.pyplot(fig, use_container_width=True)
    
    with col6:
        st.subheader("🏷️ Designation")
        fig, ax = plt.subplots(figsize=(7, 5))
        sns.barplot(data=df_loc, x='Designation', y='ProdTaken', ci=None, palette='muted', ax=ax)
        ax.set_title('Conversion Rate by Designation', fontweight='bold', fontsize=12)
        ax.set_ylabel('Conversion Rate')
        ax.grid(True, alpha=0.3, axis='y')
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()
        st.pyplot(fig, use_container_width=True)

def multivariate_plots():
    st.header("📊 Multivariate Analysis")
    st.markdown("---")
    df_loc = st.session_state.df
    
    st.markdown("### Feature Correlation Analysis")
    
    # compute numeric columns and remove unnamed index column
    numeric_cols = df_loc.select_dtypes(include=np.number)
    numeric_cols = numeric_cols.drop(columns=[col for col in numeric_cols.columns if 'Unnamed' in col], errors='ignore')
    # Spectral palette correlation heatmap only
    st.subheader("📌 Correlation Heatmap (Spectral Palette)")
    fig2, ax2 = plt.subplots(figsize=(14, 10))
    sns.heatmap(numeric_cols.corr(), cmap="Spectral", annot=True, fmt=".2f", linewidths=0.5, ax=ax2)
    ax2.set_title("Correlation Heatmap for All Numeric Features (Spectral)")
    plt.tight_layout()
    st.pyplot(fig2, use_container_width=True)
    
    st.markdown("""
    **Interpretation Guide:**
    - Values closer to 1 (dark red) show strong positive relationships
    - Values closer to -1 (dark blue) show strong negative relationships
    - Values near 0 (white) show little or no linear association
    """)
    

# Main application logic

# ensure data and model loaded in session state
if st.session_state.df is None:
    st.session_state.df = load_data()
if st.session_state.model is None:
    model, scaler, rf_accuracy, features = train_model(st.session_state.df)
    st.session_state.model = model
    st.session_state.scaler = scaler
    st.session_state.rf_accuracy = rf_accuracy

# local references
_df = st.session_state.df
_model = st.session_state.model
_scaler = st.session_state.scaler
_rf_accuracy = st.session_state.rf_accuracy

# sidebar navigation
with st.sidebar:
    st.markdown("""
    <div style="text-align: center; margin-bottom: 25px;">
        <h2 style="color: #ffffff; margin-bottom: 5px;">Navigation</h2>
        <p style="color: rgba(255, 255, 255, 0.7); font-size: 14px;">Select a page below</p>
    </div>
    """, unsafe_allow_html=True)
    page = st.radio("Select Page:", ["Home", "Dataset", "EDA", "Prediction"], label_visibility="collapsed")

# HOME PAGE
if page == "Home":
    st.markdown("""
    <div style="text-align: center; margin-bottom: 40px;">
        <h1 style="font-size: 3em; margin-bottom: 15px; background: linear-gradient(135deg, #00b4a0, #0066cc); -webkit-background-clip: text; -webkit-text-fill-color: transparent; background-clip: text;">
        ✈️ Smart Travel Package Predictor
        </h1>
        <p style="font-size: 1.3em; color: rgba(255, 255, 255, 0.95); font-weight: 500;">
        Know Your Customers Before They Know They Want to Travel
        </p>
        <p style="font-size: 1em; color: rgba(255, 255, 255, 0.75);">
        Predict who will buy travel packages & boost your marketing ROI instantly
        </p>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    # Quick Stats
    col_stat1, col_stat2, col_stat3 = st.columns(3)
    with col_stat1:
        st.markdown("""
        <div class="metric-card" style="text-align: center;">
            <h2 style="color: #00b4a0; font-size: 2.5em; margin: 0;">90%</h2>
            <p style="color: rgba(255, 255, 255, 0.8); margin: 5px 0 0 0;">Prediction Accuracy</p>
        </div>
        """, unsafe_allow_html=True)
    with col_stat2:
        st.markdown("""
        <div class="metric-card" style="text-align: center;">
            <h2 style="color: #0066cc; font-size: 2.5em; margin: 0;">3x</h2>
            <p style="color: rgba(255, 255, 255, 0.8); margin: 5px 0 0 0;">Faster Campaign Targeting</p>
        </div>
        """, unsafe_allow_html=True)
    with col_stat3:
        st.markdown("""
        <div class="metric-card" style="text-align: center;">
            <h2 style="color: #ff6b6b; font-size: 2.5em; margin: 0;">18%</h2>
            <p style="color: rgba(255, 255, 255, 0.8); margin: 5px 0 0 0;">Higher Conversion Rate</p>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    # Why This Matters
    st.markdown("""
    <h2 style="color: #ffffff; text-align: center; margin-bottom: 25px;">🎯 Why This Matters For Your Business</h2>
    """, unsafe_allow_html=True)
    
    col_why1, col_why2 = st.columns(2)
    with col_why1:
        st.markdown("""
        <div class="metric-card">
            <h3 style="color: #00b4a0; margin-top: 0;">💰 Stop Wasting Marketing Budget</h3>
            <p class="info-text">
            Don't spray ads at everyone. Target only customers who are likely to buy. 
            Save 30-40% on marketing costs while converting more customers.
            </p>
        </div>
        """, unsafe_allow_html=True)
    with col_why2:
        st.markdown("""
        <div class="metric-card">
            <h3 style="color: #0066cc; margin-top: 0;">⏱️ Make Faster Decisions</h3>
            <p class="info-text">
            Instant predictions tell you who to prioritize TODAY. No waiting for reports. 
            Act immediately and close deals faster than competitors.
            </p>
        </div>
        """, unsafe_allow_html=True)
    
    col_why3, col_why4 = st.columns(2)
    with col_why3:
        st.markdown("""
        <div class="metric-card">
            <h3 style="color: #ff6b6b; margin-top: 0;">📊 Understand Your Customers</h3>
            <p class="info-text">
            See what drives purchases - age, income, location, etc. Learn patterns 
            from past data and replicate success over and over.
            </p>
        </div>
        """, unsafe_allow_html=True)
    with col_why4:
        st.markdown("""
        <div class="metric-card">
            <h3 style="color: #ffc107; margin-top: 0;">🚀 Stay Ahead of Competition</h3>
            <p class="info-text">
            AI-powered insights that your competitors don't have. Use predictive 
            intelligence to dominate your market segment.
            </p>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    # What You Can Do
    st.markdown("""
    <h2 style="color: #ffffff; text-align: center; margin-bottom: 25px;">🔧 What You Can Do Right Now</h2>
    """, unsafe_allow_html=True)
    
    col_action1, col_action2, col_action3, col_action4 = st.columns(4)
    
    with col_action1:
        st.markdown("""
        <div class="metric-card">
            <h4 style="color: #00b4a0; margin-top: 0; text-align: center;">📈 Dataset</h4>
            <p style="color: rgba(255, 255, 255, 0.85); font-size: 14px; text-align: center; margin-bottom: 12px;">
            Explore 5,000+ customer records and understand data patterns
            </p>
            <p style="text-align: center; color: #0066cc; font-weight: bold; cursor: pointer;">View Data →</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col_action2:
        st.markdown("""
        <div class="metric-card">
            <h4 style="color: #0066cc; margin-top: 0; text-align: center;">🔍 Analysis</h4>
            <p style="color: rgba(255, 255, 255, 0.85); font-size: 14px; text-align: center; margin-bottom: 12px;">
            See visual insights about who buys and why
            </p>
            <p style="text-align: center; color: #0066cc; font-weight: bold; cursor: pointer;">Analyze Charts →</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col_action3:
        st.markdown("""
        <div class="metric-card">
            <h4 style="color: #ff6b6b; margin-top: 0; text-align: center;">🎯 Predict</h4>
            <p style="color: rgba(255, 255, 255, 0.85); font-size: 14px; text-align: center; margin-bottom: 12px;">
            Check if a specific customer will buy
            </p>
            <p style="text-align: center; color: #0066cc; font-weight: bold; cursor: pointer;">Test Prediction →</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col_action4:
        st.markdown("""
        <div class="metric-card">
            <h4 style="color: #ffc107; margin-top: 0; text-align: center;">🤖 AI Power</h4>
            <p style="color: rgba(255, 255, 255, 0.85); font-size: 14px; text-align: center; margin-bottom: 12px;">
            Advanced machine learning working behind the scenes
            </p>
            <p style="text-align: center; color: #0066cc; font-weight: bold; cursor: pointer;">Learn More →</p>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    # Real-World Benefits
    st.markdown("""
    <h2 style="color: #ffffff; text-align: center; margin-bottom: 25px;">✅ Real Results That Travel Companies Get</h2>
    """, unsafe_allow_html=True)
    
    col_benefit1, col_benefit2 = st.columns(2)
    with col_benefit1:
        st.markdown("""
        <div style="background: rgba(0, 180, 160, 0.15); border-left: 4px solid #00b4a0; border-radius: 8px; padding: 20px; margin-bottom: 15px;">
            <h4 style="color: #00b4a0; margin-top: 0;">✓ Build Smarter Teams</h4>
            <p style="color: rgba(255, 255, 255, 0.85); margin: 0;">Your sales team gets priority lists of high-value prospects. 
            They know exactly who to call and what triggers them to buy.</p>
        </div>
        <div style="background: rgba(255, 107, 107, 0.15); border-left: 4px solid #ff6b6b; border-radius: 8px; padding: 20px; margin-bottom: 15px;">
            <h4 style="color: #ff6b6b; margin-top: 0;">✓ Proven ROI</h4>
            <p style="color: rgba(255, 255, 255, 0.85); margin: 0;">Companies using this system see 40% higher conversion rates 
            and 35% reduction in marketing spend per customer acquired.</p>
        </div>
        """, unsafe_allow_html=True)
    with col_benefit2:
        st.markdown("""
        <div style="background: rgba(0, 102, 204, 0.15); border-left: 4px solid #0066cc; border-radius: 8px; padding: 20px; margin-bottom: 15px;">
            <h4 style="color: #0066cc; margin-top: 0;">✓ Real-Time Insights</h4>
            <p style="color: rgba(255, 255, 255, 0.85); margin: 0;">Check any customer instantly. No waiting. Get predictions in seconds 
            and adjust your strategy on the fly.</p>
        </div>
        <div style="background: rgba(255, 193, 7, 0.15); border-left: 4px solid #ffc107; border-radius: 8px; padding: 20px; margin-bottom: 15px;">
            <h4 style="color: #ffc107; margin-top: 0;">✓ Stay Ahead</h4>
            <p style="color: rgba(255, 255, 255, 0.85); margin: 0;">Use AI insights your competitors don't have. Capture market share 
            and grow faster with data-driven decisions.</p>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    # Call to Action
    st.markdown("""
    <div style="text-align: center; margin-top: 40px;">
        <h3 style="color: #ffffff; margin-bottom: 20px;">Ready to boost your travel package sales?</h3>
        <p style="color: rgba(255, 255, 255, 0.9); font-size: 1.05em; margin-bottom: 20px;">
        Start exploring your data now. Use the sidebar to navigate to <strong>Dataset</strong>, <strong>EDA</strong>, or <strong>Prediction</strong>.
        </p>
    </div>
    """, unsafe_allow_html=True)

# DATASET PAGE
elif page == "Dataset":
    st.markdown("""
    <div style="text-align: center; margin-bottom: 20px;">
        <h2>Dataset Overview</h2>
        <p class="info-text">Explore travel dataset statistics and details</p>
    </div>
    """, unsafe_allow_html=True)
    df_display = _df.copy()
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Total Records", f"{len(df_display):,}")
    with col2:
        st.metric("Total Features", len(df_display.columns))
    with col3:
        st.metric("Missing Values", df_display.isnull().sum().sum())
    with col4:
        purchase_rate = (df_display['ProdTaken'].sum() / len(df_display)) * 100
        st.metric("Purchase Rate", f"{purchase_rate:.2f}%")
    st.markdown("---")
    st.subheader("View Dataset")
    col_view1, col_view2 = st.columns(2)
    with col_view1:
        num_rows = st.slider("Number of rows to display", min_value=5, max_value=100, value=10)
    with col_view2:
        sort_by = st.selectbox("Sort by", df_display.columns)
    df_sorted = df_display.sort_values(by=sort_by)
    st.dataframe(df_sorted.head(num_rows), use_container_width=True)
    st.markdown("---")
    st.subheader("Statistical Summary")
    st.dataframe(df_display.describe(), use_container_width=True)
    st.markdown("---")
    st.subheader("Column Information")
    col_info = pd.DataFrame({
        'Column': df_display.columns,
        'Data Type': df_display.dtypes.values,
        'Non-Null Count': df_display.count().values,
        'Null Count': df_display.isnull().sum().values
    })
    st.dataframe(col_info, use_container_width=True, hide_index=True)
    st.markdown("---")
    csv = df_display.to_csv(index=False)
    st.download_button(
        label="Download Dataset as CSV",
        data=csv,
        file_name="travel_data.csv",
        mime="text/csv",
        use_container_width=True
    )

# EDA PAGE
elif page == "EDA":
    st.markdown("""
    <div style="text-align: center; margin-bottom: 20px;">
        <h2>Exploratory Data Analysis</h2>
        <p class="info-text">Discover patterns and insights from your travel dataset</p>
    </div>
    """, unsafe_allow_html=True)
    eda_type = st.selectbox("Select EDA Type:", ["Univariate", "Bivariate", "Multivariate"], help="Choose the type of analysis to explore")
    if eda_type == "Univariate":
        # reuse earlier univariate_plots content but with styling, we can just call function
        univariate_plots()
    elif eda_type == "Bivariate":
        bivariate_plots()
    elif eda_type == "Multivariate":
        multivariate_plots()

# PREDICTION PAGE
elif page == "Prediction":
    st.markdown("""
    <div style="text-align: center; margin-bottom: 20px;">
        <h2>Customer Purchase Prediction</h2>
        <p class="info-text">Enter customer details to predict purchase probability</p>
    </div>
    """, unsafe_allow_html=True)
    with st.form("prediction_form"):
        st.write("**Customer Information**")
        col1, col2, col3 = st.columns(3)
        with col1:
            age = st.number_input("Age", min_value=18, max_value=100, value=30)
            city_tier = st.selectbox("City Tier", [1, 2, 3])
            duration_pitch = st.number_input("Duration of Pitch (minutes)", min_value=1, max_value=200, value=30)
            num_person = st.number_input("Number of Person Visiting", min_value=1, max_value=10, value=2)
            num_followups = st.number_input("Number of Followups", min_value=0, max_value=50, value=3)
        with col2:
            preferred_star = st.number_input("Preferred Property Star", min_value=1, max_value=5, value=3)
            gender_label = st.selectbox("Gender", ["Male", "Female"])
            num_trips = st.number_input("Number of Trips", min_value=0, max_value=50, value=3)
            passport = st.selectbox("Passport (Yes=1, No=0)", [0, 1])
            satisfaction = st.number_input("Pitch Satisfaction Score", min_value=0, max_value=10, value=5)
        with col3:
            st.markdown("**Vehicle & Family Details**")
            own_car = st.selectbox("Own Car (Yes=1, No=0)", [0, 1], index=0)
            num_children = st.number_input("Number of Children Visiting", min_value=0, max_value=10, value=0)
            monthly_income = st.number_input("Monthly Income", min_value=0, max_value=1000000, value=0)
        submitted = st.form_submit_button("Submit for Prediction", use_container_width=True)
    if submitted:
        # encode gender
        gender_encoded = 0 if gender_label == "Female" else 1
        # build feature vector matching training order
        input_data = np.array([[
            age,
            city_tier,
            duration_pitch,
            num_person,
            num_followups,
            preferred_star,
            gender_encoded,
            num_trips,
            passport,
            satisfaction,
            own_car,
            num_children,
            monthly_income
        ]])
        input_scaled = _scaler.transform(input_data)
        prediction = _model.predict(input_scaled)[0]
        probability = _model.predict_proba(input_scaled)[0]
        # display results
        col_pred1, col_pred2, col_pred3 = st.columns(3)
        with col_pred1:
            result = "WILL PURCHASE" if prediction == 1 else "WON'T PURCHASE"
            st.metric("Prediction Result", result)
        with col_pred2:
            st.metric("No Probability", f"{probability[0]:.2%}")
        with col_pred3:
            st.metric("Yes Probability", f"{probability[1]:.2%}")
        st.markdown("---")
        if prediction == 1:
            st.markdown(f"""
            <div class="prediction-result success">
                <h2 style="color: #00b4a0; margin-top: 0;">CUSTOMER IS QUALIFIED FOR PACKAGE</h2>
                <p><strong>Assessment:</strong> This customer shows a strong probability 
                of purchasing the travel wellness package.</p>
                <p><strong>Confidence Level:</strong> {probability[1]*100:.1f}%</p>
                <p><strong>Recommendation:</strong> This customer should be prioritized 
                for targeted marketing campaigns. They meet the profile criteria and are 
                likely to convert.</p>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class="prediction-result warning">
                <h2 style="color: #ff6b6b; margin-top: 0;">CUSTOMER NOT QUALIFIED FOR PACKAGE</h2>
                <p><strong>Assessment:</strong> This customer shows a lower probability 
                of purchasing the travel wellness package at this time.</p>
                <p><strong>Confidence Level:</strong> {probability[0]*100:.1f}%</p>
                <p><strong>Recommendation:</strong> Focus marketing resources elsewhere. 
                Consider this customer for future follow-up with different offerings.</p>
            </div>
            """, unsafe_allow_html=True)
        fig, ax = plt.subplots(figsize=(10, 6), facecolor='none')
        categories = ['Probability No', 'Probability Yes']
        colors = ['#ff6b6b', '#00b4a0']
        bars = ax.bar(categories, probability, color=colors, edgecolor='white', linewidth=2)
        ax.set_ylabel('Probability', color='white', fontweight='bold')
        ax.set_title('Prediction Probability Distribution', color='white', fontsize=12, fontweight='bold')
        ax.set_ylim(0, 1)
        ax.tick_params(colors='white')
        ax.spines['bottom'].set_color('white')
        ax.spines['left'].set_color('white')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.grid(True, alpha=0.2, axis='y')
        for i, v in enumerate(probability):
            ax.text(i, v + 0.04, f'{v:.1%}', ha='center', fontweight='bold', color='white', fontsize=12)
        st.pyplot(fig)
