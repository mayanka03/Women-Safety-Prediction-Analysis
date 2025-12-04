import folium # type: ignore
from folium.plugins import HeatMap # type: ignore
import pandas as pd # type: ignore
import os

# Load dataset
df = pd.read_csv(r"C:/Users/mayanka/OneDrive/图片/Desktop/WomenSafety/Women-Safety-Prediction/data/crime.csv")


# Create map centered on mean coordinates
crime_map = folium.Map(
    location=[df['latitude'].mean(), df['longitude'].mean()],
    zoom_start=12
)

# Extract heatmap points
heat_data = df[['latitude', 'longitude']].values.tolist()

# Add heatmap
HeatMap(heat_data, radius=14).add_to(crime_map)

# Output file path
output_path = "crime_heatmap.html"

# Save map
crime_map.save(output_path)

print(f"\n✔ Heatmap generated successfully!")
print(f"📍 Location: {os.path.abspath(output_path)}\n")
