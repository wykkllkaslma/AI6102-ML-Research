import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
"""
body - the text of the comment 评论的文本
rule - the rule the comment is judged to be in violation of 评论被判定为违反的规则
subreddit - the forum the comment was made in 发表评论的论坛
positive_example_{1,2} - examples of comments that violate the rule 违反规则的评论示例
negative_example_{1,2} - examples of comments that do not violate the rule 不违反规则的评论示例
rule_violation - the binary target 分类目标
"""
train_data=pd.read_csv('train.csv')
test_data=pd.read_csv('test.csv')
# train_data.info()
print(train_data.columns)
# var = train_data["rule"]
# varValue = var.value_counts()
# print("rule: \n{}".format(varValue))
"""
rule: 
rule
No legal advice: Do not offer or request legal advice(不提供法律建议：请勿提供或请求法律建议).                                                                        1017
No Advertising: Spam, referral links, unsolicited advertising, and promotional content are not allowed(禁止广告：不允许垃圾信息、推荐链接、未经请求的广告和促销内容。).    1012
Name: count, dtype: int64
"""
# var = train_data["subreddit"]
# varValue = var.value_counts()
# varValue.to_csv("new_data/subreddit.csv", sep="\t", header=True, encoding="utf-8")
for feature in ['positive_example_1','positive_example_2', 'negative_example_1', 'negative_example_2']:
    col = train_data[feature]
    varValue = col.value_counts()
    varValue.to_csv(f"new_data/{feature}.csv", sep="\t", header=True, encoding="utf-8")
print(train_data.columns[train_data.isnull().any()])
