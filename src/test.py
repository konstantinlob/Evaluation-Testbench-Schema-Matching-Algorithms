import os
import pandas as pd
from valentine import valentine_match
from valentine.algorithms import Coma

d1_path = os.path.join('../DataSources/ChEMBL/chembl_35_tables/', 'activity_properties.csv')
d2_path = os.path.join('../DataSources/ChEMBL/chembl_35_tables/', 'activities.csv')
df1 = pd.read_csv(d1_path, low_memory=False, nrows=1500)
df2 = pd.read_csv(d2_path, low_memory=False, nrows=1500)

# Instantiate matcher and run
matcher = Coma(use_instances=True)
matches = valentine_match(df1, df2, matcher)

print(matches)