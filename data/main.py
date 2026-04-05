# 生成问答对的脚本
import random
import csv
from typing import List, Dict
import multiprocessing  # 导入多进程模块

# ====================== 1. 定义问答模板（核心：覆盖多类别，保证实用性） ======================
# 每个类别对应多个(问题模板, 答案模板)，{变量}会被随机值替换
QA_TEMPLATES: Dict[str, List[Dict[str, str]]] = {
    # Linux基础操作
    "Linux基础操作": [
        {"question": "如何在Linux中查看当前目录？", "answer": "在Linux中查看当前目录使用命令：pwd"},
        {"question": "Linux中如何切换目录到{dir}？",
         "answer": "Linux中切换目录到{dir}使用命令：cd {dir}，其中{dir}可以是绝对路径或相对路径，比如cd /home、cd ..（返回上一级）"},
        {"question": "如何查看Linux系统的内核版本？",
         "answer": "查看Linux内核版本可使用命令：uname -r 或 cat /proc/version"},
        {"question": "Linux中如何查看当前登录用户？", "answer": "查看当前登录用户使用命令：who 或 w"},
        {"question": "如何在Linux中重启网络服务？",
         "answer": "重启网络服务：CentOS7/8使用systemctl restart network，Ubuntu使用systemctl restart NetworkManager"},
        {"question": "Linux中如何关闭防火墙？",
         "answer": "关闭防火墙：CentOS7/8使用systemctl stop firewalld && systemctl disable firewalld；Ubuntu使用ufw disable"},
        {"question": "如何查看Linux的磁盘使用情况？", "answer": "查看磁盘使用情况：df -h（人性化显示）或 df -i（查看inode）"},
        {"question": "Linux中如何创建新用户{user}？",
         "answer": "创建新用户{user}：useradd {user}，如需创建家目录加-m参数：useradd -m {user}"},
        {"question": "如何删除Linux中的用户{user}？",
         "answer": "删除用户{user}：userdel {user}，如需删除家目录加-r参数：userdel -r {user}"},
        {"question": "Linux中如何修改用户密码？", "answer": "修改用户密码：passwd {user}，如果是当前用户可直接passwd"},
        {"question": "Linux中如何查看系统负载？", "answer": "查看系统负载使用命令：uptime 或 w 或 top（实时）"},
        {"question": "如何在Linux中查看IP地址？", "answer": "查看IP地址：ip addr 或 ifconfig（需安装net-tools）"},
        {"question": "Linux中如何清空文件内容？",
         "answer": "清空文件内容：> filename 或 echo '' > filename 或 truncate -s 0 filename"},
        {"question": "如何在Linux中查找文件{file}？",
         "answer": "查找文件{file}：find / -name {file}（全局查找）或 locate {file}（更快，需更新数据库）"},
        {"question": "Linux中如何查看进程{pid}？",
         "answer": "查看进程{pid}：ps -ef | grep {pid} 或 top -p {pid} 或 pstree {pid}"},
    ],
    # Linux文件管理
    "Linux文件管理": [
        {"question": "Linux中如何创建新文件{file}？", "answer": "创建新文件{file}：touch {file} 或 echo '' > {file}"},
        {"question": "如何创建多级目录{dir}？", "answer": "创建多级目录{dir}：mkdir -p {dir}，比如mkdir -p /tmp/test/abc"},
        {"question": "Linux中如何复制文件{file}到{target}？",
         "answer": "复制文件{file}到{target}：cp {file} {target}，复制目录加-r参数：cp -r dir1 dir2"},
        {"question": "如何移动文件{file}到{target}？",
         "answer": "移动文件{file}到{target}：mv {file} {target}（也可用于重命名：mv oldname newname）"},
        {"question": "Linux中如何删除文件{file}？",
         "answer": "删除文件{file}：rm {file}，删除目录加-rf参数（强制递归）：rm -rf dir"},
        {"question": "如何查看文件{file}的前{n}行内容？",
         "answer": "查看文件{file}前{n}行：head -n {n} {file}，默认前10行"},
        {"question": "如何查看文件{file}的后{n}行内容？",
         "answer": "查看文件{file}后{n}行：tail -n {n} {file}，默认后10行；实时监控用tail -f {file}"},
        {"question": "Linux中如何查找文件{file}中包含{keyword}的行？",
         "answer": "查找文件{file}中{keyword}：grep '{keyword}' {file}，忽略大小写加-i，显示行号加-n"},
        {"question": "如何统计文件{file}的行数/单词数/字节数？",
         "answer": "统计文件{file}：wc -l（行数）、wc -w（单词数）、wc -c（字节数）"},
        {"question": "Linux中如何压缩文件{file}为tar.gz格式？", "answer": "压缩为tar.gz：tar -zcvf {file}.tar.gz {file}"},
        {"question": "如何解压tar.gz文件{file}？",
         "answer": "解压tar.gz：tar -zxvf {file}.tar.gz -C {dir}（指定解压目录）"},
    ],
    # Linux权限管理
    "Linux权限管理": [
        {"question": "Linux中如何查看文件{file}的权限？", "answer": "查看文件{file}权限：ls -l {file} 或 stat {file}"},
        {"question": "如何修改文件{file}的所有者为{user}？",
         "answer": "修改所有者：chown {user}:{group} {file}，仅改用户chown {user} {file}，递归改目录加-R"},
        {"question": "Linux中如何给文件{file}添加可执行权限？",
         "answer": "添加可执行权限：chmod +x {file} 或 chmod 755 {file}"},
        {"question": "chmod 777代表什么权限？",
         "answer": "chmod 777：所有者、组、其他用户均拥有读（r）、写（w）、执行（x）权限，生产环境慎用"},
        {"question": "如何递归修改目录{dir}下所有文件的权限为755？", "answer": "递归改权限：chmod -R 755 {dir}"},
        {"question": "Linux中SUID权限如何设置？",
         "answer": "设置SUID：chmod u+s {file}，执行时继承文件所有者权限，如passwd命令就是SUID权限"},
        {"question": "如何查看文件{file}的ACL权限？",
         "answer": "查看ACL权限：getfacl {file}，设置ACL：setfacl -m u:{user}:rwx {file}"},
    ],
    # Vim基础操作
    "Vim基础操作": [
        {"question": "如何进入Vim编辑器编辑文件{file}？", "answer": "进入Vim：vim {file}，新建文件直接vim 文件名"},
        {"question": "Vim中如何从普通模式切换到插入模式？",
         "answer": "普通模式→插入模式：按i（光标前）、a（光标后）、o（下一行）、O（上一行）"},
        {"question": "Vim中如何保存文件并退出？",
         "answer": "保存退出：按Esc进入普通模式，输入:wq 或 :x 回车；强制退出不保存:q!"},
        {"question": "Vim中如何仅保存文件不退出？", "answer": "仅保存：Esc后输入:w 回车，保存为新文件:w newfile"},
        {"question": "Vim中如何撤销上一步操作？", "answer": "撤销操作：Esc后按u，恢复撤销按Ctrl+r"},
        {"question": "Vim中如何删除当前行？", "answer": "删除当前行：Esc后按dd，删除{n}行按{n}dd"},
        {"question": "Vim中如何复制当前行？",
         "answer": "复制当前行：Esc后按yy，复制{n}行按{n}yy，粘贴按p（光标后）或P（光标前）"},
        {"question": "Vim中如何查找关键词{keyword}？",
         "answer": "查找关键词：Esc后输入/{keyword}回车，下一个按n，上一个按N，忽略大小写:set ic"},
        {"question": "Vim中如何替换所有{old}为{new}？",
         "answer": "全局替换：Esc后输入:%s/{old}/{new}/g 回车，确认替换加c：%s/{old}/{new}/gc"},
        {"question": "Vim中如何跳转到第{n}行？",
         "answer": "跳转到第{n}行：Esc后输入{n}gg 或 :{n} 回车，跳转到最后一行按G，第一行按gg"},
        {"question": "Vim中如何显示行号？", "answer": "显示行号：Esc后输入:set nu 回车，关闭行号:set nonu"},
    ],
    # Vim高级操作
    "Vim高级编辑": [
        {"question": "Vim中如何分屏编辑文件？", "answer": "水平分屏：:sp {file}，垂直分屏：:vsp {file}，切换分屏按Ctrl+w+w"},
        {"question": "Vim中如何批量注释多行代码？",
         "answer": "批量注释：Esc后按Ctrl+v进入块选择，选行后按I输入//（或#），再按Esc"},
        {"question": "Vim中如何批量取消注释？", "answer": "取消注释：Ctrl+v选注释符，按d删除"},
        {"question": "Vim中如何格式化代码？", "answer": "格式化代码：Esc后按gg=G（从第一行到最后一行自动缩进）"},
        {"question": "Vim中如何保存只读文件？", "answer": "保存只读文件：Esc后输入:w !sudo tee % 回车，输入密码即可"},
        {"question": "Vim中如何查找并删除包含{keyword}的行？", "answer": "删除包含{keyword}的行：:g/{keyword}/d 回车"},
        {"question": "Vim中如何设置自动缩进？",
         "answer": "设置自动缩进：:set autoindent 或 :set ai，设置缩进为4个空格：:set shiftwidth=4"},
    ],
    # Git基础操作
    "Git基础操作": [
        {"question": "如何初始化Git仓库？", "answer": "初始化仓库：git init，会创建.git隐藏目录"},
        {"question": "Git中如何克隆远程仓库{repo}？",
         "answer": "克隆仓库：git clone {repo}，指定目录git clone {repo} dirname"},
        {"question": "Git中如何查看工作区状态？", "answer": "查看状态：git status，简化输出git status -s"},
        {"question": "如何将文件{file}添加到暂存区？",
         "answer": "添加到暂存区：git add {file}，添加所有文件git add . 或 git add -A"},
        {"question": "Git中如何提交暂存区文件？",
         "answer": "提交：git commit -m '提交信息'，修改最后一次提交git commit --amend"},
        {"question": "如何查看Git提交记录？",
         "answer": "查看提交记录：git log，简洁输出git log --oneline，查看指定文件git log {file}"},
        {"question": "Git中如何拉取远程仓库最新代码？", "answer": "拉取代码：git pull，等价于git fetch + git merge"},
        {"question": "如何推送本地代码到远程仓库？",
         "answer": "推送代码：git push origin {branch}，首次推送加-u：git push -u origin {branch}"},
        {"question": "Git中如何撤销工作区修改？", "answer": "撤销工作区：git checkout -- {file}，撤销所有git checkout ."},
        {"question": "如何从暂存区撤销文件{file}？", "answer": "暂存区撤销：git reset HEAD {file}"},
    ],
    # Git分支管理
    "Git分支管理": [
        {"question": "Git中如何查看所有分支？", "answer": "查看分支：git branch（本地），git branch -a（含远程）"},
        {"question": "如何创建新分支{branch}？",
         "answer": "创建分支：git branch {branch}，创建并切换git checkout -b {branch}"},
        {"question": "Git中如何切换分支{branch}？", "answer": "切换分支：git checkout {branch} 或 git switch {branch}"},
        {"question": "如何合并分支{branch}到当前分支？",
         "answer": "合并分支：git merge {branch}，冲突时需手动解决后git add + git commit"},
        {"question": "Git中如何删除本地分支{branch}？",
         "answer": "删除本地分支：git branch -d {branch}，强制删除git branch -D {branch}"},
        {"question": "如何删除远程分支{branch}？", "answer": "删除远程分支：git push origin --delete {branch}"},
        {"question": "Git中如何解决分支合并冲突？",
         "answer": "解决冲突：1. git status查看冲突文件；2. 编辑文件删除冲突标记；3. git add 冲突文件；4. git commit完成合并"},
        {"question": "如何将当前分支提交变基到master？",
         "answer": "变基：git rebase master，解决冲突后git rebase --continue，放弃变基git rebase --abort"},
    ],
    # Shell脚本基础
    "Shell脚本基础": [
        {"question": "Shell脚本的开头#!/bin/bash是什么意思？",
         "answer": "#!/bin/bash指定脚本解释器为bash，也可写#!/bin/sh（兼容模式）"},
        {"question": "如何给Shell脚本{script}添加执行权限？",
         "answer": "添加执行权限：chmod +x {script}.sh，执行脚本：./{script}.sh 或 bash {script}.sh"},
        {"question": "Shell脚本中如何定义变量{var}？",
         "answer": "定义变量：{var}='值' 或 {var}=123，使用变量：echo ${var}"},
        {"question": "Shell中如何获取命令行参数？",
         "answer": "获取参数：$0（脚本名）、$1（第一个参数）、$2（第二个），$#（参数个数），$*（所有参数）"},
        {"question": "Shell脚本中if条件判断如何写？",
         "answer": "if判断：if [ $a -eq $b ]; then echo '相等'; fi（-eq等于，-ne不等，-gt大于）"},
        {"question": "Shell中如何循环遍历数组{arr}？", "answer": "遍历数组：for i in ${arr[@]}; do echo $i; done"},
        {"question": "Shell脚本中如何读取用户输入？", "answer": "读取输入：read -p '提示语' var，输入内容存入var变量"},
        {"question": "Shell中如何重定向命令输出到文件{file}？",
         "answer": "重定向：ls > {file}（覆盖），ls >> {file}（追加），ls 2> {file}（重定向错误）"},
        {"question": "Shell中如何判断文件{file}是否存在？",
         "answer": "判断文件存在：if [ -f {file} ]; then echo '存在'; fi；目录用-d，可执行用-x"},
    ],
    # Docker基础操作
    "Docker基础操作": [
        {"question": "如何查看Docker版本？", "answer": "查看Docker版本：docker -v 或 docker version"},
        {"question": "Docker中如何启动/停止容器{container}？",
         "answer": "启动容器：docker start {container}；停止容器：docker stop {container}；强制停止docker kill {container}"},
        {"question": "如何查看运行中的Docker容器？",
         "answer": "查看运行中容器：docker ps，查看所有容器（含停止）docker ps -a"},
        {"question": "Docker中如何拉取镜像{image}？", "answer": "拉取镜像：docker pull {image}:tag（指定版本，默认latest）"},
        {"question": "如何创建并运行Docker容器？",
         "answer": "创建运行：docker run -d -p 8080:80 --name {name} {image}（-d后台，-p端口映射）"},
        {"question": "Docker中如何进入运行中的容器{container}？",
         "answer": "进入容器：docker exec -it {container} /bin/bash 或 docker exec -it {container} sh"},
        {"question": "如何删除Docker容器{container}？",
         "answer": "删除容器：docker rm {container}，强制删除运行中容器docker rm -f {container}"},
        {"question": "如何删除Docker镜像{image}？",
         "answer": "删除镜像：docker rmi {image}，强制删除docker rmi -f {image}（需先删依赖容器）"},
        {"question": "Docker中如何查看容器日志{container}？",
         "answer": "查看日志：docker logs {container}，实时日志docker logs -f {container}，最后100行docker logs --tail=100 {container}"},
    ],
    # MySQL基础操作
    "MySQL基础操作": [
        {"question": "如何登录MySQL数据库？",
         "answer": "登录MySQL：mysql -u {user} -p{password} -h {host} -P {port}，-p后无空格直接跟密码（不推荐），或-p回车输密码"},
        {"question": "MySQL中如何查看所有数据库？", "answer": "查看所有数据库：show databases;"},
        {"question": "如何创建MySQL数据库{db}？", "answer": "创建数据库：create database {db} default charset utf8mb4;"},
        {"question": "MySQL中如何切换数据库{db}？", "answer": "切换数据库：use {db};"},
        {"question": "如何查看当前数据库的所有表？", "answer": "查看表：show tables;"},
        {"question": "MySQL中如何查询表{table}的所有数据？", "answer": "查询所有数据：select * from {table};"},
        {"question": "MySQL中如何按条件{cond}查询数据？", "answer": "条件查询：select * from {table} where {cond};"},
        {"question": "如何退出MySQL客户端？", "answer": "退出MySQL：exit 或 quit 或 \\q"},
        {"question": "MySQL中如何修改密码？",
         "answer": "修改密码：ALTER USER '{user}'@'%' IDENTIFIED BY '{new_pwd}'; 然后flush privileges;"},
    ]
}

# ====================== 2. 定义随机变量池（用于填充模板） ======================
# 随机目录
DIR_POOL = ["/home", "/root", "/tmp", "/var/log", "/usr/local", "../", "./", "/opt"]
# 随机用户名
USER_POOL = ["test", "dev", "admin", "user1", "user2", "root", "app", "mysql"]
# 随机文件名
FILE_POOL = ["test.txt", "app.log", "config.conf", "data.csv", "script.sh", "main.py"]
# 随机进程ID
PID_POOL = [str(random.randint(1000, 9999)) for _ in range(20)]
# 随机数字（行数/数量）
NUM_POOL = [str(random.randint(1, 100)) for _ in range(20)]
# 随机关键词
KEYWORD_POOL = ["error", "success", "test", "log", "config", "data", "user"]
# 随机分支名
BRANCH_POOL = ["dev", "test", "feature/user", "bugfix/123", "release/v1.0", "master"]
# 随机仓库地址
REPO_POOL = ["https://github.com/test/test.git", "git@github.com:test/test.git"]
# 随机组名
GROUP_POOL = ["root", "admin", "dev", "test"]
# 随机变量名
VAR_POOL = ["name", "age", "path", "count", "status", "msg"]
# 随机数组
ARR_POOL = ["(1 2 3)", "(a b c)", "(file1 file2 file3)"]
# 随机容器/镜像名
CONTAINER_POOL = ["nginx", "mysql", "redis", "python", "ubuntu", "centos"]
# 随机数据库名
DB_POOL = ["test_db", "dev_db", "app_db", "user_db"]
# 随机表名
TABLE_POOL = ["user", "order", "log", "product", "config"]
# 随机条件
COND_POOL = ["id=1", "name='test'", "status>0", "create_time>'2025-01-01'"]
# 随机旧/新值
OLD_NEW_POOL = [("old", "new"), ("error", "info"), ("123", "456")]


# ====================== 3. 生成问答对的核心函数 ======================
def generate_qa_pair(template: Dict[str, str]) -> Dict[str, str]:
    """填充模板中的变量，生成具体的问答对"""
    question = template["question"]
    answer = template["answer"]

    # 替换各类变量
    if "{dir}" in question or "{dir}" in answer:
        rand_dir = random.choice(DIR_POOL)
        question = question.replace("{dir}", rand_dir)
        answer = answer.replace("{dir}", rand_dir)

    if "{user}" in question or "{user}" in answer:
        rand_user = random.choice(USER_POOL)
        question = question.replace("{user}", rand_user)
        answer = answer.replace("{user}", rand_user)

    if "{file}" in question or "{file}" in answer:
        rand_file = random.choice(FILE_POOL)
        question = question.replace("{file}", rand_file)
        answer = answer.replace("{file}", rand_file)

    if "{pid}" in question or "{pid}" in answer:
        rand_pid = random.choice(PID_POOL)
        question = question.replace("{pid}", rand_pid)
        answer = answer.replace("{pid}", rand_pid)

    if "{n}" in question or "{n}" in answer:
        rand_n = random.choice(NUM_POOL)
        question = question.replace("{n}", rand_n)
        answer = answer.replace("{n}", rand_n)

    if "{keyword}" in question or "{keyword}" in answer:
        rand_keyword = random.choice(KEYWORD_POOL)
        question = question.replace("{keyword}", rand_keyword)
        answer = answer.replace("{keyword}", rand_keyword)

    if "{branch}" in question or "{branch}" in answer:
        rand_branch = random.choice(BRANCH_POOL)
        question = question.replace("{branch}", rand_branch)
        answer = answer.replace("{branch}", rand_branch)

    if "{repo}" in question or "{repo}" in answer:
        rand_repo = random.choice(REPO_POOL)
        question = question.replace("{repo}", rand_repo)
        answer = answer.replace("{repo}", rand_repo)

    if "{group}" in question or "{group}" in answer:
        rand_group = random.choice(GROUP_POOL)
        question = question.replace("{group}", rand_group)
        answer = answer.replace("{group}", rand_group)

    if "{var}" in question or "{var}" in answer:
        rand_var = random.choice(VAR_POOL)
        question = question.replace("{var}", rand_var)
        answer = answer.replace("{var}", rand_var)

    if "{arr}" in question or "{arr}" in answer:
        rand_arr = random.choice(ARR_POOL)
        question = question.replace("{arr}", rand_arr)
        answer = answer.replace("{arr}", rand_arr)

    if "{container}" in question or "{container}" in answer:
        rand_container = random.choice(CONTAINER_POOL)
        question = question.replace("{container}", rand_container)
        answer = answer.replace("{container}", rand_container)

    if "{image}" in question or "{image}" in answer:
        rand_image = random.choice(CONTAINER_POOL)
        question = question.replace("{image}", rand_image)
        answer = answer.replace("{image}", rand_image)

    if "{name}" in question or "{name}" in answer:
        rand_name = random.choice(CONTAINER_POOL)
        question = question.replace("{name}", rand_name)
        answer = answer.replace("{name}", rand_name)

    if "{script}" in question or "{script}" in answer:
        rand_script = random.choice(["test", "deploy", "backup", "monitor"])
        question = question.replace("{script}", rand_script)
        answer = answer.replace("{script}", rand_script)

    if "{db}" in question or "{db}" in answer:
        rand_db = random.choice(DB_POOL)
        question = question.replace("{db}", rand_db)
        answer = answer.replace("{db}", rand_db)

    if "{table}" in question or "{table}" in answer:
        rand_table = random.choice(TABLE_POOL)
        question = question.replace("{table}", rand_table)
        answer = answer.replace("{table}", rand_table)

    if "{cond}" in question or "{cond}" in answer:
        rand_cond = random.choice(COND_POOL)
        question = question.replace("{cond}", rand_cond)
        answer = answer.replace("{cond}", rand_cond)

    if "{old}" in question or "{old}" in answer:
        old, new = random.choice(OLD_NEW_POOL)
        question = question.replace("{old}", old).replace("{new}", new)
        answer = answer.replace("{old}", old).replace("{new}", new)

    if "{host}" in question or "{host}" in answer:
        rand_host = ["localhost", "127.0.0.1", "192.168.1.100"][random.randint(0, 2)]
        question = question.replace("{host}", rand_host)
        answer = answer.replace("{host}", rand_host)

    if "{port}" in question or "{port}" in answer:
        rand_port = ["3306", "3307", "3308"][random.randint(0, 2)]
        question = question.replace("{port}", rand_port)
        answer = answer.replace("{port}", rand_port)

    if "{password}" in question or "{password}" in answer:
        rand_pwd = ["123456", "root123", "Admin@123"][random.randint(0, 2)]
        question = question.replace("{password}", rand_pwd)
        answer = answer.replace("{password}", rand_pwd)

    if "{new_pwd}" in question or "{new_pwd}" in answer:
        rand_new_pwd = ["654321", "root456", "Admin@456"][random.randint(0, 2)]
        question = question.replace("{new_pwd}", rand_new_pwd)
        answer = answer.replace("{new_pwd}", rand_new_pwd)

    return {"question": question, "answer": answer}


def generate_qa_batch(args):
    """
    修改后：不再实时检查去重，只管生成。
    """
    num_to_gen, category_templates = args
    batch_qa = []
    all_categories = list(category_templates.keys())

    # 这里改用 for 循环，生成固定数量，彻底避免死循环
    for _ in range(num_to_gen):
        category = random.choice(all_categories)
        template = random.choice(category_templates[category])
        # 直接调用你原来的 generate_qa_pair
        qa = generate_qa_pair(template)
        batch_qa.append({"category": category, **qa})
    return batch_qa


def generate_2000_qa_pairs() -> List[Dict[str, str]]:
    """
    修改后：移除 Manager，改在主进程最后统一去重。
    """
    total_needed = 2000
    cpu_cores = multiprocessing.cpu_count()

    # 每个进程多生成 30% 的量，确保去重后依然够 2000 条
    per_worker_num = int((total_needed / cpu_cores) * 1.3)

    tasks = [(per_worker_num, QA_TEMPLATES) for _ in range(cpu_cores)]

    print(f"正在启动 {cpu_cores} 个进程并行生成...")
    with multiprocessing.Pool(processes=cpu_cores) as pool:
        results = pool.map(generate_qa_batch, tasks)

    # 1. 汇总所有进程的结果
    all_raw_data = [item for batch in results for item in batch]

    # 2. 在主进程中极速去重（Python 字典去重在万级数据量下是微秒级的）
    unique_data = {}
    for item in all_raw_data:
        # 以问题作为 Key 去重
        if item["question"] not in unique_data:
            unique_data[item["question"]] = item
        if len(unique_data) >= total_needed:
            break

    # 3. 转换为列表并打乱
    final_list = list(unique_data.values())
    random.shuffle(final_list)

    return final_list


def worker_task(num_to_generate: int):
    """每个进程独立生成，不进行跨进程通信"""
    local_results = []
    all_categories = list(QA_TEMPLATES.keys())

    for _ in range(num_to_generate * 2):  # 多生成一倍，方便后期去重
        category = random.choice(all_categories)
        template = random.choice(QA_TEMPLATES[category])
        qa = generate_qa_pair(template)  # 调用你原有的填充逻辑
        local_results.append({"category": category, **qa})
    return local_results


# ====================== 4. 生成CSV文件 ======================
if __name__ == "__main__":
    # 生成2000条问答对
    qa_list = generate_2000_qa_pairs()
    print(f"成功生成{len(qa_list)}条问答对")

    # 写入CSV文件（UTF-8编码，适配MySQL导入）
    csv_path = "programmer_qa_2000.csv"
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["category", "question", "answer"])
        writer.writeheader()
        writer.writerows(qa_list)

    print(f"数据已写入CSV文件：{csv_path}")
    print("示例数据：")
    for i in range(5):
        print(f"类别：{qa_list[i]['category']}")
        print(f"问题：{qa_list[i]['question']}")
        print(f"答案：{qa_list[i]['answer']}")
        print("-" * 50)
