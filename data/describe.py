"""Print TinyShakespeare dataset summary statistics."""
from data.corpus import load_data

if __name__ == "__main__":
    print(load_data().describe())
