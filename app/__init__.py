from flask import Flask
from flask_sqlalchemy import SQLAlchemy
from flask_login import LoginManager
from config import Config
import os

db = SQLAlchemy()
login_manager = LoginManager()


def _migrate_schema():
    """Add columns introduced after the initial schema (SQLite has no ALTER ORM helper)."""
    import sqlalchemy as sa
    from .models import Prediction

    inspector = sa.inspect(db.engine)
    columns = {c['name'] for c in inspector.get_columns(Prediction.__tablename__)}
    if 'confidence' not in columns:
        db.session.execute(sa.text('ALTER TABLE prediction ADD COLUMN confidence FLOAT DEFAULT 0.0'))
    if 'gradcam' not in columns:
        db.session.execute(sa.text('ALTER TABLE prediction ADD COLUMN gradcam VARCHAR(200)'))
    db.session.commit()

def create_app():
    app = Flask(__name__)
    app.config.from_object(Config)

    db.init_app(app)
    login_manager.init_app(app)
    login_manager.login_view = 'auth.login'

    from .models import User

    with app.app_context():
        db.create_all()
        _migrate_schema()

    from .routes import main
    from .auth import auth

    app.register_blueprint(main)
    app.register_blueprint(auth)

    os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

    return app
