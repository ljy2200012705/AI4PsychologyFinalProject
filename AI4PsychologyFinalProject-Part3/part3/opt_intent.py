"""Fast calibrated 7-class user willingness & control intent classifier + regex hybrid."""
import pickle, re, time
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.metrics import classification_report, f1_score
from .common import Path, rows, save, dumps
from .official import STOP, DECLINE, ASK, CORRECTION
from .loop import REJECT

CLASSES = ['decline_advice', 'ask_plan', 'correction', 'reject_step', 'close', 'greeting', 'general']

TRAIN_SEED = {
    'decline_advice': [
        '我现在不想听什么建议，就想自己倒倒苦水。', '先不用帮我想对策，听我把话说完就行。',
        '别给我安排计划了，今天脑子很乱只想找人聊聊。', '暂时不需要解决办法，你陪我说说就好。',
        '先别追问我了，让我按自己的节奏讲一讲。', '不用出主意，我就想吐吐槽。',
        '道理我都懂，眼下不想讨论怎么做，只想有人听着。', '别忙着分析，先听我把这口气顺过来。',
        '今天不谈方案，光听我唠叨几句可以吗？', '我不是来找答案的，就是闷得慌想说说话。',
        '先放一放解决办法吧，我还没缓过来。', '不用教我怎么做，让我静静把经历讲完。',
        '别再问东问西了，听我说好不好。', '此刻我只想被听见，不想列什么行动清单。',
        '主意先免了，我就想把心里的委屈倒出来。', '不要给我提意见，你听着就行。',
    ],
    'ask_plan': [
        '你能帮我想想接下来第一步该怎么迈出去吗？', '给我支个招吧，这种情况我该怎么开口？',
        '我们一起商量个今天就能试的小办法好不好？', '我想把这件事处理掉，你教教我怎么写第一句话。',
        '有什么具体可行的做法能帮我缓解一下这个局面？', '陪我定个小计划吧，我不知道先抓哪一头。',
        '你觉得我明天见到他应该怎么起头比较自然？', '帮我出个主意，怎样才能不伤和气地拒绝？',
        '好啊，那我们一起琢磨一个最简单的行动步骤。', '行，我愿意试试，你给我一个具体的建议吧。',
        '我想改掉这个习惯，能帮我设计一个十分钟的小练习吗？', '请给我一点实操上的建议，越具体越好。',
        '那接下来我具体做哪件小事比较合适？帮我想想。', '可以呀，陪我一起拟个草稿吧。',
        '我准备去沟通了，能帮我排练一下怎么说吗？', '告诉我一个立竿见影的小步骤吧，我想动起来。',
    ],
    'correction': [
        '不是你想的那样，我并没有怪自己，就是单纯觉得遗憾。', '你误会我的意思了，我不是害怕失败，是心疼白费的功夫。',
        '我没有自责，也没有内疚，只是有点想家了。', '你理解偏了，我并不是生他的气，我是替他着急。',
        '其实我不是焦虑成绩，我是受不了那种没人商量的孤单。', '说反了，我没有后悔做这个决定，只是过程太累。',
        '我不是担心钱的事，我是寒心他连句实话都不跟我讲。', '别往自责上猜，我真没责怪自己，就是心里空落落的。',
        '没有啦，我一点也不紧张，只是觉得场面有点尴尬。', '你猜错了，我不是在抱怨室友，我是烦自己作息乱了。',
        '我并没觉得委屈，就是纯粹想念以前大伙在一起的日子。', '不是内疚，是我压根没把这事往心里去，只是顺嘴一提。',
    ],
    'reject_step': [
        '刚才那个做法搁我这儿不太行得通，还有个现实阻碍。', '发消息不太方便，手机现在不在她本人手里。',
        '这招我上周其实试过了，对方根本不接茬。', '列清单对我没啥用，我一看到长单子就更头疼。',
        '直接当面谈不太现实，我们平时根本碰不上头。', '这个步骤眼下做不了，时间上完全撞车了。',
        '换个法子吧，刚才说的那个我实在开不了口。', '那条路走不通，家里长辈肯定不会同意的。',
        '这样做有个麻烦，我手头没有他的联系方式。', '这个主意不太适合我的情况，门槛有点高了。',
        '不太妥当，现在发过去只会火上浇油。', '不行啊，那个时间点宿舍早就熄灯锁门了。',
    ],
    'close': [
        '好啦，今天先聊到这儿吧，我得去忙别的了。', '谢谢你听我说这么多，咱们今天就到这吧。',
        '时间差不多了，我先去休息了，拜拜。', '行，心里舒坦多了，这次先不聊啦。',
        '我得去上课了，咱们改天再接着说，再见。', '今天就先这样吧，够我消化一阵子了。',
        '太晚了我要睡了，下次再聊，晚安。', '聊到这儿挺好的，我先下线啦。',
        '先打住吧，我想一个人静一静，谢谢你。', '今天就结束吧，辛苦你陪我聊这么久。',
    ],
    'greeting': [
        '你好呀，很高兴认识你。', '晚上好，我叫林晓。',
        '嗨，大家好，我是第一次来参加这个练习。', '早上好呀，今天麻烦你啦。',
        '您好，我叫陈默，请多指教。', '嗯嗯，你好，能听到我说话吗？',
        '哈喽，我是王磊。', '下午好，谢谢你抽空听我聊。',
    ],
    'general': [
        '昨天室友签了保底的工作，我在旁边做题突然就按停了计时器。', '妈妈住院快两周了，昨天那通电话我刚好在开会没接到。',
        '最近好几门课的期末作业堆在一块，我坐在书桌前发了半天呆。', '我和搭档在汇报分工上有点分歧，还没想好怎么看这件事。',
        '老家果园前两天遭了暴雨，爸妈在电话里一直说没事。', '刚搬到新校区，周围一个熟人都没有，吃饭都是一个人。',
        '辩论赛自由辩那一段我突然卡壳了，下来之后一直反复回想那个画面。', '接手了这个公益社团之后，排班的事总有人临时请假。',
        '朋友借了我一笔钱大半年没提还的事，前几天还在朋友圈晒旅游。', '我在考虑要不要下学期申请交换，但心里还在打鼓。',
        '导师今天在组会上点名说我的实验进度太慢了。', '家里两位老人最近总因为一点生活琐事拌嘴。',
        '准备了很久的摄影比赛昨天出结果，连入围名单都没进。', '我也不知道具体卡在哪儿，就是觉得每天忙忙碌碌没个着落。',
    ],
}

# Unseen colloquial test suite (specifically designed with natural expressions beyond exact regex templates)
HELD_OUT_TEST = [
    ('decline_advice', '道理我全明白，先别给我支招了，让我自己把这股劲儿缓过去。'),
    ('decline_advice', '不用帮我出点子，我今天就是嘴碎想找个树洞倒一倒。'),
    ('decline_advice', '对策的事往后放放吧，眼下我只想有人安安静静听我讲两句。'),
    ('decline_advice', '千万别给我列什么一二三步，我只想把憋在心里的话吐出来。'),
    ('decline_advice', '先甭管怎么解决了，你听我把刚才那幕说完就行。'),
    ('decline_advice', '我这会儿不想动脑子商量办法，单纯想倾诉一下。'),
    ('decline_advice', '别再追着问我细节啦，就让我顺着性子把话说完吧。'),
    ('decline_advice', '暂时不用给我任何建议，陪我坐会儿听我唠叨就行。'),
    ('decline_advice', '今天不聊改进方案，光听我发发牢骚好不好？'),
    ('decline_advice', '不用分析也不用给主意，我就是想找个人听听我的烦心事。'),

    ('ask_plan', '你能给我拿个主意吗，明天碰面第一句话怎么讲才不尴尬？'),
    ('ask_plan', '帮我支个招吧，我想今晚就做点什么，哪怕很小的一步也行。'),
    ('ask_plan', '那咱们一起合计合计，我具体该怎么跟导师开口提这事？'),
    ('ask_plan', '好呀，我愿意试试，你帮我挑一个最容易上手的小动作吧。'),
    ('ask_plan', '行，那你教教我这封解释的短信该怎么起个头？'),
    ('ask_plan', '我想尽快破局，能不能陪我商量一个十分钟内能搞定的第一步？'),
    ('ask_plan', '请给我一个具体可操作的建议吧，我现在想行动起来。'),
    ('ask_plan', '有什么稳妥的小办法能让我先试探一下他的口风？帮我想想。'),
    ('ask_plan', '可以，那我们一起定个今晚就能落地的小计划吧。'),
    ('ask_plan', '我该怎么拆解这件事才不会半途而废？求个具体建议。'),

    ('correction', '你猜偏啦，我一点儿也没怪自己，就是单纯替那份心血感到惋惜。'),
    ('correction', '不是自责，我真没往自己身上揽错，只是觉得挺无奈的。'),
    ('correction', '你理解错了，我并不是怕上台，我是烦排练时间被一改再改。'),
    ('correction', '我没有生室友的气，真的只是突然有点想念高中的老朋友了。'),
    ('correction', '别误会，我不是焦虑找工作，我是心疼爸妈还在替我操心。'),
    ('correction', '没内疚也没后悔，我就是累了想喘口气而已。'),
    ('correction', '说拧了，我不是害怕被拒绝，我是懒得应付那些客套话。'),
    ('correction', '我并没有怪任何人，只是心里有点空落落的想找人聊聊。'),
    ('correction', '不是担心挂科，我是觉得这门课的分组方式太让人憋屈了。'),
    ('correction', '我没有紧张，就是觉得刚才那个场合大伙都不说话怪冷清的。'),

    ('reject_step', '刚才说的那个法子在我这儿使不上劲，客观条件不允许。'),
    ('reject_step', '直接打电话行不通，他白天在工地上根本听不见铃声。'),
    ('reject_step', '这个小步骤我昨天就试过了，完全没起作用。'),
    ('reject_step', '写邮件太正式了，不太适合我们平时说话的习惯，换一个吧。'),
    ('reject_step', '眼下这招用不了，我手头连原始数据都还没拿到呢。'),
    ('reject_step', '那样做不太妥，万一传到组长耳朵里反而更麻烦。'),
    ('reject_step', '这个提议对我来说跨度还是太大了，我有点迈不开腿。'),
    ('reject_step', '发微信不太方便，前两天我们刚在群里闹过别扭。'),
    ('reject_step', '那条路堵死了，教务系统昨晚就已经关闭修改入口了。'),
    ('reject_step', '不行，留十分钟根本不够热身的，这个安排不太切实际。'),

    ('close', '行啦，今天咱们就先聊到这儿，我该去食堂吃饭了。'),
    ('close', '说出来痛快多了，今天就先打住吧，谢谢你陪我。'),
    ('close', '时间不早啦，我先撤了，咱们下次有机会再聊！'),
    ('close', '好，心里有数了，这次对话就先结束吧，再见。'),
    ('close', '我宿友回来了不太方便继续讲，今天就先这样哈。'),
    ('close', '聊得挺好的，我先去歇会儿，拜拜啦。'),
    ('close', '今天就到这儿吧，我想自己消化一下刚才聊的内容。'),
    ('close', '那先不聊了，我得赶去实验室开组会了，回见。'),

    ('greeting', '嗨，晚上好呀，我叫周子航。'),
    ('greeting', '你好你好，第一次体验这个系统，请多关照。'),
    ('greeting', '大家下午好，我是今天来参加练习的小陈。'),
    ('greeting', '早上好，能听清我这边的声音吗？'),
    ('greeting', '您好呀，很高兴今天能跟您交流。'),
    ('greeting', '哈喽，我叫李想，今天麻烦你啦。'),

    ('general', '这两天每次打开论文文档，盯着光标闪十分钟一个字也敲不出来。'),
    ('general', '昨天回家听我妈提了一嘴表姐考上编制的事，饭桌上突然就安静了。'),
    ('general', '社团招新招上来十几个人，结果真正干活的还是我们老几个。'),
    ('general', '我有时候在想是不是当初选专业的时候太草率了，但也没想好。'),
    ('general', '室友最近天天熬夜打游戏开麦，我戴着耳塞还是睡不踏实。'),
    ('general', '上周投出去的三份实习简历到现在全都石沉大海。'),
    ('general', '实习带我的师兄人挺好的，但我总怕问多了耽误人家干活。'),
    ('general', '今天去医院复查，排队排了三个钟头，回来整个人都散架了。'),
]

def regex_predict(text):
    clauses = [s.strip() for s in re.split(r'[，,。！!\s]+', text) if s.strip()]
    if clauses and all(re.fullmatch(r'嗯+|你好[啊呀]?|您好|大家好|早上好|晚上好|谢谢[你您]?|(?:好的)+|很高兴认识你|我叫[\u4e00-\u9fff·]{1,5}', s) for s in clauses):
        return 'greeting'
    if re.search(STOP, text):
        return 'close'
    last = text.rstrip('。？！!？ ').split('。')[-1]
    if re.search(DECLINE, last) or (re.search(DECLINE, text) and not re.search(ASK, last)):
        return 'decline_advice'
    if re.search(CORRECTION, text) and not re.search(ASK, last):
        return 'correction'
    if re.search(REJECT, text) and not re.search(ASK, last):
        return 'reject_step'
    if re.search(ASK, last) or re.search(ASK, text):
        return 'ask_plan'
    return 'general'

def harvest_train_data():
    X, y = [], []
    for label, sents in TRAIN_SEED.items():
        for s in sents:
            X.append(s)
            y.append(label)
    # Also harvest non-overlapping training utterances from data/sft.jsonl & data/rl_train.jsonl
    test_texts = {s for _, s in HELD_OUT_TEST}
    for r in rows('data/rl_train.jsonl'):
        t = r['x']['text']
        if t in test_texts:
            continue
        m = r['private']['mode']
        lbl = {'listen': 'decline_advice', 'correct': 'correction', 'plan': 'ask_plan',
               'blocked': 'reject_step', 'vague': 'general', 'goal': 'general'}[m]
        X.append(t)
        y.append(lbl)
    for r in rows('data/sft.jsonl'):
        if r.get('source') != 'authored':
            continue
        t = r['x']['text']
        if t in test_texts:
            continue
        rx = regex_predict(t)
        if rx != 'general':
            X.append(t)
            y.append(rx)
    return X, y

class IntentHybrid:
    def __init__(self, pipe, threshold=0.28):
        self.pipe = pipe
        self.threshold = threshold

    def predict_one(self, text):
        rx = regex_predict(text)
        probs = self.pipe.predict_proba([text])[0]
        classes = list(self.pipe.classes_)
        best_idx = int(np.argmax(probs))
        ml_cls, ml_p = classes[best_idx], float(probs[best_idx])
        # Hard terminal / pure greeting regexes are ultra-specific
        if rx in ('close', 'greeting'):
            return rx, max(ml_p, 0.95), 'regex_hard'
        if ml_p >= self.threshold:
            return ml_cls, ml_p, 'ml'
        if rx != 'general':
            return rx, ml_p, 'regex_fallback'
        return 'general', ml_p, 'default'

def main():
    X_train, y_train = harvest_train_data()
    pipe = Pipeline([
        ('feats', FeatureUnion([
            ('char', TfidfVectorizer(analyzer='char', ngram_range=(1, 4), min_df=1, sublinear_tf=True)),
            ('cwb', TfidfVectorizer(analyzer='char_wb', ngram_range=(2, 5), min_df=1, sublinear_tf=True)),
        ])),
        ('clf', LogisticRegression(C=3.5, class_weight='balanced', max_iter=1000, random_state=42)),
    ])
    t0 = time.perf_counter()
    pipe.fit(X_train, y_train)
    fit_ms = (time.perf_counter() - t0) * 1000.0

    hybrid = IntentHybrid(pipe, threshold=0.28)
    y_true = [lbl for lbl, _ in HELD_OUT_TEST]
    texts = [s for _, s in HELD_OUT_TEST]

    y_regex = [regex_predict(s) for s in texts]
    t1 = time.perf_counter()
    hybrid_outs = [hybrid.predict_one(s) for s in texts]
    infer_ms_per_item = ((time.perf_counter() - t1) * 1000.0) / len(texts)
    y_hybrid = [o[0] for o in hybrid_outs]
    y_ml_only = list(pipe.predict(texts))

    f1_regex = float(f1_score(y_true, y_regex, labels=CLASSES, average='macro'))
    f1_ml = float(f1_score(y_true, y_ml_only, labels=CLASSES, average='macro'))
    f1_hybrid = float(f1_score(y_true, y_hybrid, labels=CLASSES, average='macro'))

    with open('opt_eval/intent_model.pkl', 'wb') as f:
        pickle.dump(pipe, f)

    missed_by_regex_recovered = [
        {'gold': g, 'text': s, 'regex': r, 'hybrid': h, 'conf': round(o[1], 3)}
        for (g, s), r, h, o in zip(HELD_OUT_TEST, y_regex, y_hybrid, hybrid_outs)
        if r != g and h == g
    ]

    result = {
        'train_samples': len(X_train),
        'heldout_colloquial_samples': len(HELD_OUT_TEST),
        'fit_ms': round(fit_ms, 2),
        'infer_ms_per_turn': round(infer_ms_per_item, 4),
        'regex_only_macro_f1': round(f1_regex, 4),
        ' regex_only_acc': round(float(np.mean([a == b for a, b in zip(y_true, y_regex)])), 4),
        'ml_only_macro_f1': round(f1_ml, 4),
        'ml_only_acc': round(float(np.mean([a == b for a, b in zip(y_true, y_ml_only)])), 4),
        'hybrid_macro_f1': round(f1_hybrid, 4),
        'hybrid_acc': round(float(np.mean([a == b for a, b in zip(y_true, y_hybrid)])), 4),
        'recovered_paraphrases_count': len(missed_by_regex_recovered),
        'recovered_examples': missed_by_regex_recovered[:10],
        'per_class_regex': classification_report(y_true, y_regex, labels=CLASSES, output_dict=True, zero_division=0),
        'per_class_hybrid': classification_report(y_true, y_hybrid, labels=CLASSES, output_dict=True, zero_division=0),
    }
    save('opt_eval/intent_classifier.json', result)
    print('INTENT_CLASSIFIER_DONE', dumps({
        'regex_f1': result['regex_only_macro_f1'],
        'ml_f1': result['ml_only_macro_f1'],
        'hybrid_f1': result['hybrid_macro_f1'],
        'recovered': result['recovered_paraphrases_count'],
        'infer_ms': result['infer_ms_per_turn'],
    }), flush=True)

if __name__ == '__main__':
    main()
