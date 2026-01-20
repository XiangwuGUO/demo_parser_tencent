# -*- coding: utf-8 -*-
import json
import logging
import time
import datetime
import base64
import hmac
import hashlib
import requests
import random
import uuid

API_VERSION = "v2.03"

logging.basicConfig(
    format='[%(asctime)s][%(levelname)5s][%(thread)d:%(filename)s:%(lineno)s %(funcName)s] %(message)s',
    # level=logging.INFO)
    level=logging.DEBUG)


def get_simple_auth(source, SecretId, SecretKey):
    dateTime = datetime.datetime.utcnow().strftime('%a, %d %b %Y %H:%M:%S GMT')
    auth = "hmac id=\"" + SecretId + "\", algorithm=\"hmac-sha1\", headers=\"date source\", signature=\""
    signStr = "date: " + dateTime + "\n" + "source: " + source
    sign = hmac.new(SecretKey.encode(), signStr.encode(), hashlib.sha1).digest()
    sign = base64.b64encode(sign).decode()
    sign = auth + sign + "\""
    return sign, dateTime


class Api:
    def __init__(self, host, user, apikey):
        self.host = host
        self.user = user
        self.apikey = apikey
        self.timeout = 3600  # 超时时间

    def get_header(self):
        source = 'xxxxxx'  # 签名水印值，可填写任意值
        sign, dateTime = get_simple_auth(source, self.user, self.apikey)
        headers = {'Apiversion': API_VERSION, 'Authorization': sign, 'Date': dateTime, 'Source': source}
        return headers

    def call_data_eval(self):
        base_url = self.host + '/api/v1/data_eval'

        data = {
            "request_id": str(uuid.uuid4()),
            "model_marker": "api_azure_openai_gpt-5.2-chat-latest",
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "value": "Hey what's your version?"
                        }
                    ]
                }
            ],
            "params": {
            },
            "timeout": 6000
        }

        print(data)

        headers = dict(self.get_header())
        rsp = requests.post(url=base_url, headers=headers, json=data, timeout=self.timeout)
        return rsp


HOST = "trpc-gpt-eval.production.polaris"  # 生产
api = Api("http://{}:8080".format(HOST), "dG8hOz74_zihangjiang", "E9jPQGqeTraJePQD")  # 生产

ret = api.call_data_eval()

print(ret)

logging.info('%s', ret.status_code)
logging.info(json.dumps(ret.json(), indent=2, ensure_ascii=False))  # r.json()是json对象，indent表示缩进，ensure_ascii设置编码

time.sleep(2)
