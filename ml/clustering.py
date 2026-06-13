import pandas as pd

def cluster_jobs(df, n_clusters=6):
    df = df.copy()
    df["cluster"] = 0
    df["pca_x"] = 0
    df["pca_y"] = 0
    return df


def top_skills_per_cluster(df):
    return {}