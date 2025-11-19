import pandas

f1 = pandas.read_csv("corn.csv")
f2 = pandas.read_csv("meat.csv")
f3 = f1[["Area","Year","Corn"]].merge(f2[["Area","Year","meat"]],on=["Area","Year"] , how="inner")

f4 = pandas.read_csv("wheat.csv")
f5 = f3[["Area","Year","Corn","meat"]].merge(f4[["Area","Year","wheat"]],on=["Area","Year"] , how="inner")

f6 = pandas.read_csv("population.csv")
f7 = f5[["Area","Year","Corn","meat","wheat"]].merge(f6[["Area","Year","population"]],on=["Area","Year"] , how="inner")


f7.to_csv("data.csv",index=False)

