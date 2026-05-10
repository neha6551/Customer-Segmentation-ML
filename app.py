import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
import plotly.express as px

# 1. Page Setup
st.set_page_config(page_title="Universal Customer Analytics", layout="wide")

# 2. Sidebar - Control Panel
st.sidebar.title("Control Panel")

st.sidebar.subheader("Data Source")
uploaded_file = st.sidebar.file_uploader("Upload your CSV file", type=["csv"])

analysis_mode = st.sidebar.selectbox(
    "Select Analysis Mode", 
    ["Data Overview", "Visual EDA", "K-Means Clustering"]
)

# 3. Load Data Logic
@st.cache_data
def load_data(file):
    if file is not None:
        return pd.read_csv(file)
    else:
        try:
            return pd.read_csv('Mall_Customers.csv')
        except:
            return None

df = load_data(uploaded_file)

# 4. Main Header
st.title("📊 Advanced Customer Segmentation & Analytics")
if uploaded_file:
    st.success(f"Successfully loaded: {uploaded_file.name}")
else:
    st.info("Using default dataset: Mall_Customers.csv")

if df is not None:
    # --- MODE 1: DATA OVERVIEW ---
    if analysis_mode == "Data Overview":
        st.subheader("Dataset Preview")
        st.dataframe(df, use_container_width=True)
        
        st.subheader("Statistical Summary")
        st.write(df.describe())

    # --- MODE 2: VISUAL EDA ---
    elif analysis_mode == "Visual EDA":
        st.subheader("Exploratory Data Analysis")
        
        if 'Gender' in df.columns:
            col1, col2 = st.columns(2)
            with col1:
                st.write("**Gender Distribution**")
                fig_pie = px.pie(df, names='Gender', hole=0.4, color_discrete_sequence=['#1C83E1', '#FF4B4B'])
                st.plotly_chart(fig_pie, use_container_width=True)
            with col2:
                numeric_cols = df.select_dtypes(include=['number']).columns.tolist()
                if len(numeric_cols) >= 2:
                    st.write(f"**{numeric_cols[0]} vs {numeric_cols[1]}**")
                    fig_scatter = px.scatter(df, x=numeric_cols[0], y=numeric_cols[1], color='Gender')
                    st.plotly_chart(fig_scatter, use_container_width=True)
        else:
            st.warning("Please ensure your dataset has a 'Gender' column for full visual EDA.")

    # --- MODE 3: K-MEANS CLUSTERING ---
    elif analysis_mode == "K-Means Clustering":
        st.subheader("Machine Learning Segmentation")
        
        numeric_cols = df.select_dtypes(include=['number']).columns.tolist()
        
        if len(numeric_cols) >= 2:
            # Feature Selection
            col_x = st.sidebar.selectbox("Select Feature 1 (X)", numeric_cols, index=min(2, len(numeric_cols)-1))
            col_y = st.sidebar.selectbox("Select Feature 2 (Y)", numeric_cols, index=min(3, len(numeric_cols)-1))
            X_data = df[[col_x, col_y]].values

            # --- NEW: ELBOW METHOD SECTION ---
            st.write("### 1. Finding Optimal Clusters (Elbow Method)")
            with st.expander("Why use the Elbow Method?"):
                st.write("The Elbow Method helps find the 'K' value where adding more clusters doesn't significantly improve the model. Look for the 'bend' in the graph.")
            
            wcss = []
            for i in range(1, 11):
                km = KMeans(n_clusters=i, init='k-means++', random_state=42)
                km.fit(X_data)
                wcss.append(km.inertia_)

            fig_elbow, ax_elbow = plt.subplots(figsize=(10, 4))
            ax_elbow.plot(range(1, 11), wcss, marker='o', color='#1C83E1', linestyle='--')
            ax_elbow.set_title('Elbow Method Analysis')
            ax_elbow.set_xlabel('Number of clusters (K)')
            ax_elbow.set_ylabel('WCSS')
            st.pyplot(fig_elbow)
            
            st.markdown("---")
            
            # Cluster Selection
            st.write("### 2. Final Segmentation")
            clusters = st.sidebar.slider("Set K based on Elbow Chart", 2, 10, 5)
            
            # ML Logic
            model = KMeans(n_clusters=clusters, init='k-means++', random_state=42)
            y_kmeans = model.fit_predict(X_data)
            df['Cluster'] = y_kmeans.astype(str)

            # Export Results Button
            st.sidebar.markdown("---")
            st.sidebar.subheader("Export Results")
            csv_data = df.to_csv(index=False).encode('utf-8')
            st.sidebar.download_button(
                label="📥 Download Segments as CSV",
                data=csv_data,
                file_name='customer_segments.csv',
                mime='text/csv',
            )

            # Visualizations
            col_plot1, col_plot2 = st.columns([1, 1])
            
            with col_plot1:
                st.write("**2D Cluster Distribution**")
                fig_2d, ax = plt.subplots()
                sns.scatterplot(x=X_data[:,0], y=X_data[:,1], hue=y_kmeans, palette='viridis', s=100, ax=ax)
                plt.scatter(model.cluster_centers_[:,0], model.cluster_centers_[:,1], s=250, c='red', marker='X', label='Centroids')
                st.pyplot(fig_2d)

            with col_plot2:
                if len(numeric_cols) >= 3:
                    st.write("**3D Space Visualization**")
                    fig_3d = px.scatter_3d(df, x=numeric_cols[0], y=col_x, z=col_y,
                                           color='Cluster', height=450)
                    st.plotly_chart(fig_3d, use_container_width=True)
        else:
            st.error("Dataset needs at least 2 numeric columns for clustering.")
else:
    st.error("Please upload a CSV file or check your local dataset.")