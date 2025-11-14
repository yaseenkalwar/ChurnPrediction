import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

st.set_page_config(page_title="Customer Churn Prediction App", layout="wide")

st.markdown(
    """
    <h1 style='text-align: center;'>📊 Customer Churn Prediction App</h1>
    """,
    unsafe_allow_html=True
)

col1, col2 = st.columns(2)

with col1:
    file = st.file_uploader('Choose a file for model training:', type=['csv'])
    if file is not None:
        file = pd.read_csv(file)
        y = file['Churn']
        x = pd.get_dummies(file.drop('Churn', axis=1)) 

        st.subheader("Dataset Preview")
        st.dataframe(file.head())

        st.write("### Basic Info")
        st.write(file.describe())
        st.write("**Shape of Data:**", file.shape)
        st.write("**Missing Values per Column:**")
        st.write(file.isnull().sum())

        if st.checkbox("Show Correlation Heatmap"):
            fig, ax = plt.subplots(figsize=(10, 6))
            sns.heatmap(file.corr(numeric_only=True), annot=True, cmap="coolwarm", ax=ax)
            st.pyplot(fig, use_container_width=True)
    else:
        st.warning('Please upload a file to continue.')

with col2:
    data2 = st.file_uploader('Choose a file for predictions:', type=['csv'])
    if file is not None and data2 is not None:
        data2 = pd.read_csv(data2)
        file2 = pd.get_dummies(data2)

        file2 = file2.reindex(columns=x.columns, fill_value=0)

        st.subheader("Dataset Preview")
        st.dataframe(file2.head())

        selected_model = st.selectbox('Select the Model:', ['Logistic Regression', 'Decision Tree', 'Random Forest'])
        button = st.button('Continue')

        if button:           
            with st.spinner('Working...'):
                if selected_model == 'Logistic Regression':
                    model = LogisticRegression(max_iter=1000)
                    model.fit(x, y) 
                    predictions = model.predict(file2)
                    st.success('Done')

                elif selected_model == 'Decision Tree':
                    model = DecisionTreeClassifier(criterion='gini', random_state=42)
                    model.fit(x, y)
                    predictions = model.predict(file2)
                    st.success('Done')

                else:
                    model = RandomForestClassifier(n_estimators=100, random_state=42)
                    model.fit(x, y)
                    predictions = model.predict(file2)
                    st.success('Done')

                my_data = data2.copy() 
                my_data['Churn'] = predictions
                st.write("### Predictions Preview")
                st.dataframe(my_data.head(), use_container_width=True)

                csv = my_data.to_csv(index=False).encode('utf-8')   
                st.download_button(
                    label="Download Results (CSV)",
                    data=csv,
                    file_name='churn_predictions.csv',
                    mime='text/csv'
                )
    else:
        st.warning('Please upload a file to continue.')