import folium
from folium.plugins import HeatMap
import pandas as pd 

df = pd.read_csv("crime.csv")

# Create map centered around mean coordinates
crime_map = folium.Map(location=[df['latitude'].mean(), df['longitude'].mean()], zoom_start=12)

# Extract heatmap data
heat_data = df[['latitude', 'longitude']].values.tolist()

HeatMap(heat_data, radius=12).add_to(crime_map)

# Save map
crime_map.save("crime_heatmap.html")
crime_map
