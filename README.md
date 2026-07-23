# Movie Recommendation System

A simple movie recommendation system built with Python using the MovieLens dataset.

## Project Overview

This project includes:
- `data.py`: A Python script that loads movie and rating data from the MovieLens dataset.
- `data/movies.csv`: Movie metadata including movie titles and genres.
- `data/ratings.csv`: User ratings for movies.

The system provides two recommendation approaches:
1. Content-based filtering using movie genres and TF-IDF.
2. Item-based collaborative filtering using user ratings.

## Requirements

- Python 3.8+
- pandas
- scikit-learn

## Installation

1. Create and activate a virtual environment (optional but recommended):
   ```bash
   python -m venv venv
   .\venv\Scripts\activate
   ```

2. Install dependencies:
   ```bash
   pip install pandas scikit-learn
   ```

## Usage

Run the script from the project root:

```bash
python data.py
```

The script will load the datasets and print example recommendations for:
- `Toy Story (1995)` using content-based filtering
- `Matrix, The (1999)` using collaborative filtering

## Notes

- The datasets are loaded from the `data/` directory.
- The script filters to popular movies with at least 20 ratings.

## GitHub

Drop the project folder into your GitHub repository and push the code once your repository access is configured.
