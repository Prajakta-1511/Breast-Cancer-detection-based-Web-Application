
# Breast Cancer Prediction Web Application

This project is a web application for predicting breast cancer from ultrasound images using a Convolutional Neural Network (CNN) model built with PyTorch.

## Project Structure

```
breast-cancer-prediction/
├── data/
│   ├── raw/                # Raw dataset
│   ├── processed/          # Processed dataset
├── src/
│   ├── data_prep.py        # Data loading and preprocessing
│   ├── model.py            # CNN model definition
│   ├── train.py            # Model training and evaluation scripts
│   ├── predict.py          # Script for making predictions
│   ├── app.py              # Flask web application
│   ├── utils.py            # Utility functions
├── notebooks/
│   ├── EDA.ipynb           # Exploratory Data Analysis notebook
├── requirements.txt        # Python dependencies
├── README.md               # Project documentation
```

## How to Run

1. Clone the repository:
    ```bash
    git clone https://github.com/your_username/breast-cancer-prediction.git
    cd breast-cancer-prediction
    ```

2. Install dependencies:
    ```bash
    pip install -r requirements.txt
    ```

3. Prepare the dataset:
    - Place your dataset in the `data/raw` directory, organized into `benign`, `malignant`, and `normal` subdirectories.

4. Train the model:
    ```bash
    python src/train.py
    ```

5. Run the web application:
    ```bash
    python src/app.py
    ```

6. Access the web application:
    - Open your browser and go to `http://127.0.0.1:5000`.

## License

This project is licensed under the MIT License.
