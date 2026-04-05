# retrieval/bm25_search.py
# 导入 BM25 算法
from rank_bm25 import BM25Okapi
# 导入数值计算库
import numpy as np
# 导入文本预处理
from ..utils.preprocess import preprocess_text
# 导入日志和配置
from base import logger, Config

class BM25Search:
    def __init__(self, redis_client, mysql_client):
        # 初始化日志
        self.logger = logger
        # 初始化配置
        self.config = Config()
        # 初始化 Redis 客户端
        self.redis_client = redis_client
        # 初始化 MySQL 客户端
        self.mysql_client = mysql_client
        # 初始化 BM25 模型
        self.bm25 = None
        # 初始化问题列表
        self.questions = None
        # 初始化原始问题
        self.original_questions = None
        # 动态阈值
        self.dynamic_threshold = None
        # 查询计数器（用于定期更新缓存）
        self.query_count = 0
        # 缓存更新间隔（每N次查询后更新）
        self.cache_update_interval = getattr(self.config, 'CACHE_UPDATE_INTERVAL', 100)
        # 加载数据
        self._load_data()

    def _load_data(self):
        # 加载数据
        original_key = "qa_original_questions"
        tokenized_key = "qa_tokenized_questions"
        # 从 Redis 获取原始问题
        self.original_questions = self.redis_client.get_data(original_key)
        # 从 Redis 获取分词问题
        tokenized_questions = self.redis_client.get_data(tokenized_key)
        # 如果 Redis 中没有数据，从 MySQL 加载
        if not self.original_questions or not tokenized_questions:
            # 从 MySQL 获取问题
            self.original_questions = self.mysql_client.fetch_questions()
            if not self.original_questions:
                # 记录无问题警告
                self.logger.warning("未加载到问题")
                return
            # 分词问题
            tokenized_questions = [preprocess_text(q) for q in self.original_questions]
            # 存储原始问题到 Redis
            self.redis_client.set_data(original_key, [(q) for q in self.original_questions])
            # 存储分词问题到 Redis
            self.redis_client.set_data(tokenized_key, tokenized_questions)
        # 设置问题列表
        self.questions = tokenized_questions
        # 初始化 BM25 模型
        self.bm25 = BM25Okapi(self.questions)
        # 计算动态阈值
        self._calculate_dynamic_threshold()
        # 记录 BM25 初始化成功
        self.logger.info(f"BM25 模型初始化完成，动态阈值: {self.dynamic_threshold:.4f}")

    def _softmax(self, scores):
        # 计算 Softmax 分数
        exp_scores = np.exp(scores - np.max(scores))
        # 返回归一化分数
        return exp_scores / exp_scores.sum()
    
    def _calculate_dynamic_threshold(self):
        """
        计算动态阈值：计算所有原问题的分数，用最低分作为阈值
        """
        try:
            if not self.questions or len(self.questions) == 0:
                self.dynamic_threshold = 0.53  # 默认阈值
                self.logger.warning("问题列表为空，使用默认阈值 0.53")
                return
            
            # 计算所有问题的分数
            all_scores = []
            for question in self.questions:
                if question:  # 确保问题不为空
                    query_tokens = question  # 已经是分词后的
                    scores = self.bm25.get_scores(query_tokens)
                    softmax_scores = self._softmax(scores)
                    # 获取该问题对应的最高分（自己对自己的匹配度）
                    max_score = np.max(softmax_scores)
                    all_scores.append(max_score)
            
            if all_scores:
                # 使用最低分作为阈值
                self.dynamic_threshold = float(np.min(all_scores))
                self.logger.info(f"动态阈值计算完成: {self.dynamic_threshold:.4f} (基于 {len(all_scores)} 个问题)")
            else:
                self.dynamic_threshold = 0.53
                self.logger.warning("无法计算动态阈值，使用默认值 0.53")
        except Exception as e:
            self.logger.error(f"计算动态阈值失败: {e}，使用默认值 0.53")
            self.dynamic_threshold = 0.53
    
    def _update_top_qa_by_freq(self):
        """
        根据频率更新Redis中的热门问答对
        从MySQL中获取频率最高的N条问答对，更新到Redis
        """
        try:
            # 从MySQL获取频率最高的问答对
            top_qa = self.mysql_client.fetch_top_qa_by_freq(limit=1000)  # 获取前1000条
            if not top_qa:
                self.logger.warning("未获取到热门问答对")
                return
            
            # 更新Redis缓存
            original_key = "qa_original_questions"
            tokenized_key = "qa_tokenized_questions"
            
            # 提取问题和分词问题
            questions = [qa['question'] for qa in top_qa]
            tokenized_questions = [preprocess_text(q) for q in questions]
            
            # 更新Redis
            self.redis_client.set_data(original_key, questions)
            self.redis_client.set_data(tokenized_key, tokenized_questions)
            
            # 重新加载数据
            self.original_questions = questions
            self.questions = tokenized_questions
            self.bm25 = BM25Okapi(self.questions)
            
            # 重新计算动态阈值
            self._calculate_dynamic_threshold()
            
            self.logger.info(f"成功更新Redis缓存，共 {len(questions)} 条问答对")
        except Exception as e:
            self.logger.error(f"更新热门问答对失败: {e}")

    def search(self, query, threshold=None):
        # 搜索查询
        if not query or not isinstance(query, str):
            # 记录无效查询
            self.logger.error("无效查询")
            # 返回 None 和 False
            return None, False
        
        # 使用动态阈值（如果未指定）
        if threshold is None:
            threshold = self.dynamic_threshold if self.dynamic_threshold is not None else 0.53
        
        # 增加查询计数
        self.query_count += 1
        
        # 定期更新缓存（每N次查询后）
        if self.query_count % self.cache_update_interval == 0:
            self.logger.info(f"达到缓存更新间隔 ({self.cache_update_interval})，开始更新热门问答对")
            self._update_top_qa_by_freq()
        
        # 检查 Redis 缓存
        cached_answer = self.redis_client.get_answer(query)
        if cached_answer:
            # 返回缓存答案
            return cached_answer, False
        try:
            # 分词查询
            query_tokens = preprocess_text(query)
            # 计算 BM25 分数
            scores = self.bm25.get_scores(query_tokens)
            # 计算 Softmax 分数
            softmax_scores = self._softmax(scores)
            # 获取最高分索引
            best_idx = softmax_scores.argmax()
            # 获取最高分
            best_score = softmax_scores[best_idx]
            # 检查是否超过阈值
            if best_score >= threshold:
                # 获取原始问题
                original_question = self.original_questions[best_idx]
                # 获取答案
                answer = self.mysql_client.fetch_answer(original_question)
                if answer:
                    # 缓存答案
                    self.redis_client.set_data(f"answer:{query}", answer)
                    # 记录搜索成功
                    self.logger.info(f"搜索成功，Softmax 相似度: {best_score:.3f}")
                    # 返回答案和 False
                    return answer, False
            # 记录无可靠答案
            self.logger.info(f"未找到可靠答案，最高 Softmax 相似度: {best_score:.3f}")
            # 返回 None 和 True
            return None, True
        except Exception as e:
            # 记录搜索失败
            self.logger.error(f"搜索失败: {e}")
            # 返回 None 和 True
            return None, True
