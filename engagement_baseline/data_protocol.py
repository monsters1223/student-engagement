"""Frozen v1 frame sampling and four-class reporting conventions."""
import numpy as np

def frame_indices(frame_count, count=32):
    if not isinstance(frame_count,(int,np.integer)) or frame_count<1 or count<1:
        raise ValueError('Positive integer frame count required')
    return np.minimum(((np.arange(count)+.5)*frame_count/count).astype(np.int64),frame_count-1)

def classification_metrics(target,prediction):
    y=np.asarray(target);p=np.asarray(prediction)
    if y.ndim!=1 or p.shape!=y.shape or not len(y) or not np.isin(y,[0,1,2,3]).all() or not np.isin(p,[0,1,2,3]).all():
        raise ValueError('Nonempty aligned four-class labels required')
    cm=np.zeros((4,4),dtype=np.int64)
    np.add.at(cm,(y.astype(int),p.astype(int)),1)
    support=cm.sum(1);predicted=cm.sum(0);tp=cm.diagonal()
    precision=np.divide(tp,predicted,out=np.zeros(4),where=predicted>0)
    recall=np.divide(tp,support,out=np.zeros(4),where=support>0)
    f1=np.divide(2*tp,support+predicted,out=np.zeros(4),where=support+predicted>0)
    return {'n':len(y),'accuracy':float(tp.sum()/len(y)), 'macro_f1':float(f1.mean()),
            'balanced_accuracy':float(recall.mean()) if (support>0).all() else None,
            'all_four_classes_present':bool((support>0).all()),'ordinal_mae':float(np.abs(y-p).mean()),
            'confusion_matrix_true_rows':cm.tolist(),
            'per_class':[{'label':i,'support':int(support[i]),'predicted':int(predicted[i]),'precision':float(precision[i]),'recall':float(recall[i]) if support[i] else None,'f1':float(f1[i])} for i in range(4)]}
