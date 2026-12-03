import pandas as pd 
import matplotlib.pyplot as plt 
from sklearn.cluster import KMeans 
from sklearn.preprocessing import StandarScaler 


data = {
    "Income": [
        20, 22, 25, 28, 30,
        60, 62, 65, 68, 70,
        90, 92, 95, 98, 100
    ],

    "Spending": [
        80, 85, 78, 82, 88,
        40, 45, 42, 38, 44,
        15, 20, 18, 12, 17
    ]
}

df = pd.DataFrame(data)

scalar = StandarScaler()

x = scalar.fit_transform(df) 

model = KMeans(
    n_clusters = 3 ,
    random_state = 42 , 
    n_init = 10 
) 
model.fit(x) 
df["cluster"] = model.labels_