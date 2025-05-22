from flask import Flask, request, render_template, url_for, redirect
import os
from werkzeug.utils import secure_filename
from predict import predict

app = Flask(__name__, template_folder='../templates', static_folder='../static')
UPLOAD_FOLDER = os.path.join(app.static_folder, 'uploads')
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

@app.route('/')
def home():
    return render_template('home.html')

@app.route('/upload', methods=['GET', 'POST'])
def upload_file():
    if request.method == 'POST':
        file = request.files['file']
        if file:
            filename = secure_filename(file.filename)
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(filepath)
            prediction, confidence = predict(filepath)  # 🟢 Unpack both values
            return redirect(url_for('result', filename=filename, prediction=prediction, confidence=confidence))
    return render_template('upload.html')

@app.route('/result')
def result():
    filename = request.args.get('filename')
    prediction = request.args.get('prediction')
    confidence = request.args.get('confidence', type=float)  # 🟢 Add confidence
    return render_template('result.html', filename=filename, prediction=prediction, confidence=confidence)

@app.route('/info')
def info():
    return render_template('info.html')

@app.route('/donate')
def donate():
    return render_template('donate.html')

if __name__ == "__main__":
    app.run(debug=True)
