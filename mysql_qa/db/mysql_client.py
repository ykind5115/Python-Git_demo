import os
# 添加系统路径
import re
import pandas as pd
import pymysql
from typing import Optional

# 导入 MySQL 连接库
import pymysql
# 导入pandas
import pandas as pd
# 导入配置和日志
from base.config import Config
from base.logger import logger


# mysql客户端类
class MySQLClient():
    # 初始化
    def __init__(self):
        # 初始化日志
        self.logger = logger
        # 连接数据库
        try:
            self.connection = pymysql.connect(
                host=Config().MYSQL_HOST,
                user=Config().MYSQL_USER,
                password=Config().MYSQL_PASSWORD,
                database=Config().MYSQL_DATABASE,
                autocommit=False  # 设置自动提交，方便增删改操作(手动提交更放心)
            )
            # 创建游标
            self.cursor = self.connection.cursor()
            logger.info("Connected to MySQL Server")
        except Exception as e:
            self.logger.error(f"MySQL client error: {e}")
            raise e

    def query_tables(self):
        try:
            self.cursor.execute("SHOW TABLES")
            tables = self.cursor.fetchall()
            return [table[0] for table in tables]
        except Exception as e:
            self.logger.error(f"Error querying tables: {e}")
            return []

    def create_table(self, table_name):
        create_table_query = f'''
            CREATE TABLE IF NOT EXISTS {table_name} (
                id INT AUTO_INCREMENT PRIMARY KEY,
                category VARCHAR(20),
                question VARCHAR(1000),
                answer VARCHAR(1000)
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;  
        '''
        try:
            self.cursor.execute(create_table_query)
            self.logger.info(f"{table_name}表创建成功")
        except pymysql.MySQLError as e:
            self.logger.error(f"表创建失败: {e}")
            raise

    def insert_data(self, csv_path: str, table_name: str = "rag_table"):
        """
        从CSV批量插入数据到MySQL表
        :param csv_path: CSV文件路径
        :param table_name: 目标表名（默认rag_table）
        """
        # 定义需要的列名映射（CSV列名 → 数据库列名）
        csv_to_db_cols = {
            "category": "category",
            "question": "question",
            "answer": "answer"
        }
        insert_cols = list(csv_to_db_cols.values())  # ['category', 'question', 'answer']
        csv_required_cols = list(csv_to_db_cols.keys())  # ['问题类别', '问题', '答案']

        try:
            # 1. 读取CSV并校验列名
            data = pd.read_csv(csv_path)
            missing_cols = [col for col in csv_required_cols if col not in data.columns]
            if missing_cols:
                raise KeyError(f"CSV文件缺少必要列：{missing_cols}，需要的列：{csv_required_cols}")

            # 2. 提取需要的列并处理空值（避免插入NULL时的异常）
            insert_data = data[csv_required_cols].fillna("").values.tolist()  # 转为二维列表
            row_count = len(insert_data)
            if row_count == 0:
                self.logger.warning(f"CSV文件{csv_path}无数据，无需插入")
                return

            # 3. 批量插入（核心优化：一次执行多条插入）
            placeholders = ", ".join(["(%s, %s, %s)"] * row_count)
            insert_query = f"INSERT INTO `{table_name}` ({','.join(insert_cols)}) VALUES {placeholders}"

            # 扁平化参数列表（二维列表转一维）
            flat_params = [val for row in insert_data for val in row]
            self.cursor.execute(insert_query, flat_params)

            # 4. 提交事务（关键：持久化数据）
            self.connection.commit()
            self.logger.info(f"从CSV {csv_path} 批量插入{row_count}行数据到{table_name}表成功")

        # 精准捕获不同类型异常，便于定位问题
        except FileNotFoundError:
            self.logger.error(f"CSV文件不存在：{csv_path}")
            raise
        except KeyError as e:
            self.logger.error(f"CSV列名错误：{e}")
            self.connection.rollback()
            raise
        except pymysql.MySQLError as e:
            self.logger.error(f"MySQL插入失败：{e}，CSV路径：{csv_path}")
            self.connection.rollback()
            raise
        except Exception as e:
            self.logger.error(f"未知错误插入数据：{e}，CSV路径：{csv_path}")
            self.connection.rollback()
            raise

    def fetch_questions(self, table_name: str = "rag_table") -> list:
        """
        获取指定表中所有的问题文本（适配BM25，返回纯字符串列表）
        :param table_name: 目标表名（默认rag_table）
        :return: 纯问题字符串列表，如["问题1", "问题2"]
        """
        # 表名合法性校验
        if not re.match(r'^[a-zA-Z0-9_]+$', table_name):
            self.logger.error(f"非法表名：{table_name}，仅允许字母、数字、下划线")
            return []

        try:
            # 用反引号包裹表名，兼容特殊表名
            sql = f"SELECT question FROM `{table_name}` WHERE question IS NOT NULL AND question != ''"
            self.cursor.execute(sql)
            # 提取元组中的字符串，返回纯列表（适配BM25语料构建）
            results = self.cursor.fetchall()
            question_list = [row[0].strip() for row in results if row and row[0]]
            # 日志补充获取到的问题数量
            self.logger.info(f"成功从{table_name}表获取{len(question_list)}条有效问题")
            return question_list
        except pymysql.MySQLError as e:
            self.logger.error(f"查询{table_name}表问题失败: {e}")
            return []
        except Exception as e:
            self.logger.error(f"获取问题时发生未知错误: {e}")
            return []

    def fetch_answer(self, question: str, table_name: str = "rag_table") -> str | None:
        """
        根据问题查询对应的答案（优化匹配灵活性，增加参数校验）
        :param question: 用户输入的查询问题
        :param table_name: 目标表名（默认rag_table）
        :return: 匹配到的答案字符串，无匹配则返回None
        """
        # 1. 参数校验：空问题直接返回None
        if not question or not isinstance(question, str):
            self.logger.warning("查询的问题为空或类型错误")
            return None

        # 2. 表名合法性校验
        if not re.match(r'^[a-zA-Z0-9_]+$', table_name):
            self.logger.error(f"非法表名：{table_name}")
            return None

        try:
            # 3. 优化匹配：去除首尾空格，保持参数化查询防注入
            clean_question = question.strip()
            # 用反引号包裹表名和列名，兼容特殊命名
            sql = f"SELECT answer FROM `{table_name}` WHERE TRIM(question) = %s LIMIT 1"
            self.cursor.execute(sql, (clean_question,))
            result = self.cursor.fetchone()

            # 4. 日志补充查询细节
            if result and result[0]:
                answer = result[0].strip()
                self.logger.info(f"查询问题「{clean_question}」成功匹配到答案")
                return answer
            else:
                self.logger.info(f"未查询到问题「{clean_question}」对应的答案")
                return None
        except pymysql.MySQLError as e:
            self.logger.error(f"查询问题「{question}」的答案失败: {e}")
            return None
        except Exception as e:
            self.logger.error(f"获取答案时发生未知错误（问题：{question}）: {e}")
            return None

    def add_freq_column(self, table_name: str = "rag_table"):
        """
        给表添加freq字段（记录命中次数），默认INT NOT NULL DEFAULT 0
        :param table_name: 目标表名（默认rag_table）
        """
        # 1. 表名合法性校验
        if not re.match(r'^[a-zA-Z0-9_]+$', table_name):
            self.logger.error(f"非法表名：{table_name}，仅允许字母、数字、下划线")
            raise ValueError(f"非法表名：{table_name}")

        # 2. 先检查freq字段是否已存在（避免重复添加报错）
        check_sql = """
            SELECT COUNT(*) 
            FROM INFORMATION_SCHEMA.COLUMNS 
            WHERE TABLE_SCHEMA = %s 
              AND TABLE_NAME = %s 
              AND COLUMN_NAME = 'freq'
        """
        try:
            # 执行检查（传入数据库名、表名，参数化防注入）
            self.cursor.execute(check_sql, (Config().MYSQL_DATABASE, table_name))
            exists = self.cursor.fetchone()[0] > 0

            if exists:
                self.logger.info(f"{table_name}表已存在freq字段，无需重复添加")
                return

            # 3. 不存在则添加freq字段（INT类型，默认0，非空，避免NULL影响排序）
            alter_sql = f"""
                ALTER TABLE `{table_name}` 
                ADD COLUMN `freq` INT NOT NULL DEFAULT 0 
                COMMENT '问答对命中次数，每次命中累加1' 
                AFTER `answer`;  # 放在answer字段后面，位置可选
            """
            self.cursor.execute(alter_sql)
            self.connection.commit()  # 手动提交（因autocommit=False）
            self.logger.info(f"成功给{table_name}表添加freq字段（默认值0）")

        except pymysql.MySQLError as e:
            self.logger.error(f"给{table_name}表添加freq字段失败: {e}")
            self.connection.rollback()
            raise
        except Exception as e:
            self.logger.error(f"添加freq字段时未知错误: {e}")
            self.connection.rollback()
            raise

    def update_freq_by_question(self, question: str, table_name: str = "rag_table"):
        """
        根据问题更新命中次数（freq+1）
        :param question: 命中的问题文本
        :param table_name: 目标表名
        """
        if not question or not isinstance(question, str):
            self.logger.warning("更新freq失败：问题为空或类型错误")
            return

        try:
            clean_question = question.strip()
            # 按问题精准匹配（和fetch_answer逻辑一致，避免空格问题）
            update_sql = f"""
                UPDATE `{table_name}` 
                SET `freq` = `freq` + 1 
                WHERE TRIM(`question`) = %s
            """
            self.cursor.execute(update_sql, (clean_question,))
            self.connection.commit()
            # 日志记录更新结果（影响行数=0表示未匹配到问题）
            affected_rows = self.cursor.rowcount
            if affected_rows > 0:
                self.logger.info(
                    f"问题「{clean_question}」命中次数+1，当前freq={self.get_freq_by_question(clean_question)}")
            else:
                self.logger.warning(f"更新freq失败：未找到问题「{clean_question}」")
        except pymysql.MySQLError as e:
            self.logger.error(f"更新freq失败（问题：{question}）: {e}")
            self.connection.rollback()
            raise

    # 辅助方法：获取某个问题的当前freq值
    def get_freq_by_question(self, question: str, table_name: str = "rag_table"):
        clean_question = question.strip()
        sql = f"SELECT `freq` FROM `{table_name}` WHERE TRIM(`question`) = %s LIMIT 1"
        self.cursor.execute(sql, (clean_question,))
        result = self.cursor.fetchone()
        return result[0] if result else 0

    def get_top_by_freq(self, table_name: str = "rag_table", limit: int = 400) -> list:
        """
        查询按freq降序排序的前N条问答对（含完整字段）
        :return: 字典列表，每个字典含id、category、question、answer、freq
        """
        try:
            sql = f"""
                SELECT `id`, `category`, `question`, `answer`, `freq` 
                FROM `{table_name}` 
                ORDER BY `freq` DESC, `id` ASC  # freq相同按id排序，避免随机
                LIMIT {limit}
            """
            self.cursor.execute(sql)
            results = self.cursor.fetchall()
            # 转换为字典列表（方便后续JSON序列化存入Redis）
            column_names = [desc[0] for desc in self.cursor.description]  # 获取列名
            top_qa = [dict(zip(column_names, row)) for row in results]

            self.logger.info(f"成功获取{len(top_qa)}条高频问答对")
            return top_qa
        except pymysql.MySQLError as e:
            self.logger.error(f"查询前400条高频数据失败: {e}")
            return []
        except Exception as e:
            self.logger.error(f"查询高频数据未知错误: {e}")
            return []
    
    def fetch_top_qa_by_freq(self, table_name: str = "rag_table", limit: int = 1000) -> list:
        """
        获取按频率排序的前N条问答对（别名方法，用于BM25搜索）
        :param table_name: 表名
        :param limit: 限制数量
        :return: 字典列表
        """
        return self.get_top_by_freq(table_name, limit)

    def close(self):
        # 关闭数据库连接
        try:
            # 关闭连接
            self.connection.close()
            # 记录关闭成功
            self.logger.info("MySQL 连接已关闭")
        except pymysql.MySQLError as e:
            # 记录关闭失败
            self.logger.error(f"关闭连接失败: {e}")


if __name__ == '__main__':
    mysql = MySQLClient()
    # mysql.create_table(table_name="rag_table")
    # print(mysql.query_tables())
    # res=pd.read_csv("D:\workspace\RAG_system\data\programmer_qa_2000.csv")
    # print(res.columns)
    # mysql.insert_data(csv_path="D:\workspace\RAG_system\data\programmer_qa_2000.csv", table_name="rag_table")

    question = mysql.fetch_questions()
    print(question)
    print(len(question))
    print(question[:5])
