import json
import math
import os


def ndcg(ranks, gt_ranks, K):
    dcg_value = 0.
    idcg_value = 0.
    # log_ki = []

    sranks = sorted(gt_ranks, reverse=True)

    for i in range(0, K):
        logi = math.log(i + 2, 2)
        dcg_value += ranks[i] / logi
        idcg_value += sranks[i] / logi

    return dcg_value / idcg_value


def cal_ndcg(dics, keys, label_dic, topK):
    """
    计算NDCG@K指标
    """
    temK_list = []
    for dic in dics:
        sndcg = 0.0
        for key in keys:
            rawranks = []
            for i in dic[key]:
                if str(i) in label_dic[key]:
                    rawranks.append(label_dic[key][str(i)])
                else:
                    rawranks.append(0)
            ranks = rawranks + [0] * (30 - len(rawranks))
            if sum(ranks) != 0:
                sndcg += ndcg(ranks, list(label_dic[key].values()), topK)
        temK_list.append(sndcg / len(keys))
    return temK_list


def cal_p(dics, keys, label_dic, topK):
    temK_list = []
    for dic in dics:
        sp = 0.0
        for key in keys:
            ranks = [i for i in dic[key] if str(i) in label_dic[key]]
            sp += float(len([j for j in ranks[:topK] if label_dic[key][str(j)] == 3]) / topK)
        temK_list.append(sp / len(keys))
    return temK_list


def cal_map(dics, keys, label_dic):
    map_list = []
    for dic in dics:
        smap = 0.0
        for key in keys:

            ranks = [i for i in dic[key] if str(i) in label_dic[key]]
            rels = [ranks.index(i) for i in ranks if label_dic[key][str(i)] == 3]
            tem_map = 0.0
            for rel_rank in rels:
                tem_map += float(len([j for j in ranks[:rel_rank + 1] if label_dic[key][str(j)] == 3]) / (rel_rank + 1))
            if len(rels) > 0:
                smap += tem_map / len(rels)
        map_list.append(smap / len(keys))
    return map_list


def load_files(pred_dir):
    # 加载标签文件
    label_file = 'data/label/label_top30_dict.json'
    label_dic = json.load(open(label_file, 'r'))

    # TF-IDF模型结果
    tfidf_file = os.path.join(pred_dir, 'tfidf_top100.json')
    tdic = json.load(open(tfidf_file, 'r'))

    # BM25模型结果
    bm25_file = os.path.join(pred_dir, 'bm25_top100.json')
    bdic = json.load(open(bm25_file, 'r'))

    # LMIR模型结果
    lm_file = os.path.join(pred_dir, 'lm_top100.json')
    ldic = json.load(open(lm_file, 'r'))

    # 我的模型结果
    my_file = os.path.join(pred_dir, 'res.json')
    mdic = json.load(open(my_file, 'r'))

    for key in list(label_dic.keys())[:]:
        tdic[key].reverse()
        bdic[key].reverse()
    dics = [tdic, bdic, ldic]
    # dics = [tdic, bdic, ldic, mdic]
    # # BERT模型结果
    # bert_file = os.path.join(my_pred_dir, 'bert.json')
    # if os.path.exists(bert_file):
    #     models['BERT'] = json.load(open(bert_file, 'r'))
    #
    # # Combined模型结果
    # combined_file = os.path.join(my_pred_dir, 'combined_top100.json')
    # if os.path.exists(combined_file):
    #     models['Combined'] = json.load(open(combined_file, 'r'))

    return label_dic, dics


def evaluate_all_metrics():
    """
    计算所有评估指标并将结果以表格形式输出
    """

    # 加载预测结果文件
    # 示例输出
    label_dic, dics = load_files('data/prediction')
    # 我的输出
    # label_dic, dics = load_files('my_outputs')

    # 获取查询键值
    keys = list(label_dic.keys())
    # 初始化结果存储
    results = {}
    results['NDCG@10'] = cal_ndcg(dics, keys, label_dic, 10)
    results['NDCG@20'] = cal_ndcg(dics, keys, label_dic, 20)
    results['NDCG@30'] = cal_ndcg(dics, keys, label_dic, 30)

    results['P@5'] = cal_p(dics, keys, label_dic, 5)
    results['P@10'] = cal_p(dics, keys, label_dic, 10)
    results['MAP'] = cal_map(dics, keys, label_dic)
    for result in results:
        print(result, results[result])

    # 打印表格
    print_table(results)
    return results


def print_table(results):
    """
    以表格形式打印评估结果（行列调转）
    """
    # 定义模型名称
    models = ['TF-IDF', ' BM25 ', ' LMIR ']

    # 表头
    header = ['Model'] + ['P@5', 'P@10', 'MAP', 'NDCG@10', 'NDCG@20', 'NDCG@30']
    print('| ' + ' | '.join(header) + ' |')
    print('|' + '|'.join(['-' * (len(h) + 2) for h in header]) + '|')

    # 每行数据
    for i, model in enumerate(models):
        row = [model]
        for metric in header[1:]:  # 跳过表头的第一列"Model"
            value = results[metric][i]
            row.append(f'{value:.4f}')
        print('| ' + ' | '.join(row) + ' |')


if __name__ == "__main__":
    evaluate_all_metrics()
