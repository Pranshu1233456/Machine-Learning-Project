import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

dataset=pd.read_csv(r"C:\Users\DELL\Downloads\Data.csv")

x= dataset.iloc[:, :-1].values
y=dataset.iloc[:,3].values
