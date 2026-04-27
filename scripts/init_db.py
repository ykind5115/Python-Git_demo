"""
数据库表初始化脚本：创建用户表、对话表、消息表。

用法:
    python -m scripts.init_db
"""
import hashlib
import uuid

import pymysql

from base import logger, Config


def get_connection():
    conf = Config()
    return pymysql.connect(
        host=conf.MYSQL_HOST,
        port=conf.MYSQL_PORT,
        user=conf.MYSQL_USER,
        password=conf.MYSQL_PASSWORD,
        database=conf.MYSQL_DATABASE,
        autocommit=True,
        charset="utf8mb4",
    )


def init_tables():
    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS `users` (
            `id`         INT AUTO_INCREMENT PRIMARY KEY,
            `username`   VARCHAR(64)  NOT NULL UNIQUE,
            `password`   VARCHAR(128) NOT NULL,
            `created_at` DATETIME DEFAULT CURRENT_TIMESTAMP
        ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
    """)

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS `conversations` (
            `id`          VARCHAR(36)  PRIMARY KEY,
            `user_id`     INT          NOT NULL,
            `title`       VARCHAR(255) NOT NULL DEFAULT '新对话',
            `created_at`  DATETIME DEFAULT CURRENT_TIMESTAMP,
            `updated_at`  DATETIME DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
            INDEX idx_user_id (`user_id`),
            FOREIGN KEY (`user_id`) REFERENCES `users`(`id`) ON DELETE CASCADE
        ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
    """)

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS `messages` (
            `id`              INT AUTO_INCREMENT PRIMARY KEY,
            `conversation_id` VARCHAR(36) NOT NULL,
            `role`            ENUM('user','assistant') NOT NULL,
            `content`         TEXT NOT NULL,
            `created_at`      DATETIME DEFAULT CURRENT_TIMESTAMP,
            INDEX idx_conv_id (`conversation_id`),
            FOREIGN KEY (`conversation_id`) REFERENCES `conversations`(`id`) ON DELETE CASCADE
        ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
    """)

    cursor.close()
    conn.close()
    logger.info("数据库表初始化完成 (users / conversations / messages)")


def seed_demo_user():
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT COUNT(*) FROM users WHERE username='demo'")
    if cursor.fetchone()[0] == 0:
        pw_hash = hashlib.sha256("demo123".encode()).hexdigest()
        cursor.execute(
            "INSERT INTO users (username, password) VALUES (%s, %s)",
            ("demo", pw_hash),
        )
        logger.info("已创建演示用户 demo / demo123")
    cursor.close()
    conn.close()


if __name__ == "__main__":
    init_tables()
    seed_demo_user()
