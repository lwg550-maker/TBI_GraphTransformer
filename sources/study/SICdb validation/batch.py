import numpy as np
def batches(samples,limit,width):
    start=0
    while start<len(samples):
        end=start+1
        max_length=1+len(samples[start][1][0])
        while end<len(samples) and end-start<limit:
            length=max(max_length,1+len(samples[end][1][0]))
            if (end-start+1)*length>width:break
            max_length=length
            end+=1
        yield samples[start:end]
        start=end

def score(api,model,samples,limit,width):
    result={}
    for batch in batches(samples,limit,width):
        for r in api.predict(model,batch,mortality=False):
            k=r['window_id']
            if k in result:raise ValueError('Duplicate window during inference')
            vector=np.asarray(r['embedding'],np.float32)
            if vector.shape!=(128,) or not np.isfinite(vector).all():
                raise ValueError('Invalid patient vector')
            result[k]=vector
    return result
