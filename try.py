import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import LabelEncoder

# Load the dataset
data = {
    'price': [300000, 400000, 600000, 700000, 800000],
    'area': [2000, 2500, 3000, 3500, 4000],
    'bedrooms': [3, 4, 3, 4, 5],
    'bathrooms': [2, 3, 2, 3, 4],
    'stories': [2, 2, 1, 2, 3],
    'mainroad': ['yes', 'no', 'yes', 'yes', 'yes'],
    'guestroom': ['no', 'yes', 'no', 'no', 'yes'],
    'basement': ['yes', 'no', 'yes', 'yes', 'no'],
    'hotwaterheating': ['no', 'yes', 'yes', 'no', 'yes'],
    'airconditioning': ['yes', 'no', 'yes', 'yes', 'yes'],
    'parking': [1, 2, 1, 2, 3],
    'prefarea': ['yes', 'no', 'yes', 'no', 'yes'],
    'furnishingstatus': ['semi-furnished', 'unfurnished', 'semi-furnished', 'semi-furnished', 'furnished']
}

df = pd.DataFrame(data)

# Encoding categorical variables
label_encoders = {}
for column in ['mainroad', 'guestroom', 'basement', 'hotwaterheating', 'airconditioning', 'prefarea', 'furnishingstatus']:
    label_encoders[column] = LabelEncoder()
    df[column] = label_encoders[column].fit_transform(df[column])

# Splitting the data into training and testing sets
X = df.drop('price', axis=1)
y = df['price']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Training the model
model = LinearRegression()
model.fit(X_train, y_train)

# Function to predict house price based on user input
def predict_house_price():
    print("Enter the details of the house:")
    area = int(input("Area (in sq. ft.): "))
    bedrooms = int(input("Number of bedrooms: "))
    bathrooms = int(input("Number of bathrooms: "))
    stories = int(input("Number of stories: "))
    mainroad = input("Mainroad (yes/no): ")
    guestroom = input("Guestroom (yes/no): ")
    basement = input("Basement (yes/no): ")
    hotwaterheating = input("Hot Water Heating (yes/no): ")
    airconditioning = input("Air Conditioning (yes/no): ")
    parking = int(input("Parking spaces: "))
    prefarea = input("Preferred Area (yes/no): ")
    furnishingstatus = input("Furnishing Status (furnished/semi-furnished/unfurnished): ")

    # Transform categorical inputs
    mainroad = label_encoders['mainroad'].transform([mainroad])[0]
    guestroom = label_encoders['guestroom'].transform([guestroom])[0]
    basement = label_encoders['basement'].transform([basement])[0]
    hotwaterheating = label_encoders['hotwaterheating'].transform([hotwaterheating])[0]
    airconditioning = label_encoders['airconditioning'].transform([airconditioning])[0]
    prefarea = label_encoders['prefarea'].transform([prefarea])[0]
    furnishingstatus = label_encoders['furnishingstatus'].transform([furnishingstatus])[0]

    # Make prediction
    input_data = pd.DataFrame({
        'area': [area],
        'bedrooms': [bedrooms],
        'bathrooms': [bathrooms],
        'stories': [stories],
        'mainroad': [mainroad],
        'guestroom': [guestroom],
        'basement': [basement],
        'hotwaterheating': [hotwaterheating],
        'airconditioning': [airconditioning],
        'parking': [parking],
        'prefarea': [prefarea],
        'furnishingstatus': [furnishingstatus]
    })

    return model.predict(input_data)[0]

# Test the model with user input
predicted_price = predict_house_price()
print("Predicted Price:", predicted_price)
