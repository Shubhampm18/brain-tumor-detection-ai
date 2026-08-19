from flask import Blueprint, render_template, redirect, url_for, request, current_app
from flask_login import login_required, current_user
from werkzeug.utils import secure_filename
from . import db
from .models import Prediction
from .predict import predict_image
from .gradcam import generate_gradcam
import os
import uuid

main = Blueprint('main', __name__)

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in current_app.config['ALLOWED_EXTENSIONS']

@main.route('/')
def index():
    return render_template('index.html')

@main.route('/dashboard')
@login_required
def dashboard():
    return render_template('dashboard.html')

@main.route('/upload', methods=['GET', 'POST'])
@login_required
def upload():
    if request.method == 'POST':
        file = request.files['image']
        if file and allowed_file(file.filename):
            # UUID prefix keeps one user's upload from overwriting another's.
            ext = secure_filename(file.filename).rsplit('.', 1)[1].lower()
            filename = uuid.uuid4().hex + '.' + ext
            filepath = os.path.join(current_app.config['UPLOAD_FOLDER'], filename)
            file.save(filepath)

            result, confidence, img_array = predict_image(filepath)
            gradcam_name = None
            try:
                gradcam_name = generate_gradcam(filepath, filename, img_array=img_array)
            except Exception:
                current_app.logger.warning('Grad-CAM generation failed', exc_info=True)

            new_prediction = Prediction(
                filename=filename,
                result=result,
                confidence=confidence,
                gradcam=gradcam_name,
                user_id=current_user.id,
            )
            db.session.add(new_prediction)
            db.session.commit()

            return redirect(url_for('main.result', prediction_id=new_prediction.id))
    return render_template('upload.html')


@main.route('/result/<int:prediction_id>')
@login_required
def result(prediction_id):
    prediction = Prediction.query.filter_by(id=prediction_id, user_id=current_user.id).first_or_404()
    return render_template('result.html', prediction=prediction)

@main.route('/history')
@login_required
def history():
    user_predictions = Prediction.query.filter_by(user_id=current_user.id).order_by(Prediction.date.desc()).all()
    return render_template('history.html', predictions=user_predictions)
