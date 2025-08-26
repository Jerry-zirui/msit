from stime import Condition


class KVTransfer:
    def __init__(self):
        self.req_id2msg = {}
        self.condition = Condition()

    def check(self, request):
        with self.condition:
            return request.id in self.req_id2msg

    def get_msg(self, request, key):
        with self.condition:
            msg = self.req_id2msg.get(request.id, None)
            if msg is None:
                return None
            return msg.get(key, None)

    def remove(self, request):
        with self.condition:
            self.req_id2msg.pop(request.id, None)

    def send(self, request, **msg):
        with self.condition:
            if request.id in self.req_id2msg:
                raise ValueError('request id already exists')
            self.req_id2msg[request.id] = msg


kv_transfer = KVTransfer()