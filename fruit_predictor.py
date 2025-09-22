 'EOF'
import numpy as np
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt

# Dummy data: size vs weight
size = np.array([5, 7, 9, 10, 12]).reshape(-1, 1)
weight = np.array([50, 70, 90, 100, 120])

# Train model
model = LinearRegression()
model.fit(size, weight)

# Predict
predicted_weight = model.predict(np.array([[6], [11]]))
print("Predicted weight for size 6 and 11 cm:", predicted_weight)

# Plot
plt.scatter(size, weight, color='green', label='Data')
plt.plot(size, model.predict(size), color='orange', label='Model')
plt.xlabel('Size (cm)')
plt.ylabel('Weight (g)')
plt.title('Fruit Weight Predictor')
plt.legend()
plt.show
