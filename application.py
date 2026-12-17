from flask import Flask

from config import Config
import database as db
from extensions import csrf

from routes.auth import auth_bp
from routes.dashboard import dashboard_bp
from routes.admin import admin_bp
from routes.doctor import doctor_bp


def create_app():
    app = Flask(__name__)
    app.config.from_object(Config)

    # تفعيل حماية CSRF لجميع النماذج.
    csrf.init_app(app)

    # تسجيل مسارات التطبيق.
    app.register_blueprint(auth_bp)
    app.register_blueprint(dashboard_bp)
    app.register_blueprint(admin_bp)
    app.register_blueprint(doctor_bp)

    # التحقق من بنية قاعدة البيانات الحالية.
    db.init_db()

    return app