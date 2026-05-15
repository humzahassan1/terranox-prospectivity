import matplotlib.pyplot as plt
import pandas as pd

grid = pd.read_parquet('data/processed/grid_predictions.parquet')
gv = grid[grid['probability'].notna()]

plt.figure(figsize=(14, 11))
plt.scatter(gv['lon'], gv['lat'], c=gv['probability'], cmap='RdYlGn_r', s=1.5, vmin=0, vmax=1)
plt.colorbar(label='Uranium deposit probability')
plt.xlabel('Longitude')
plt.ylabel('Latitude')
plt.title('Uranium Prospectivity Map - Colorado Plateau')
plt.savefig('figures/prospectivity_map.png')
plt.show()