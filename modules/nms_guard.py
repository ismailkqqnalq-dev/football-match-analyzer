"""Ultralytics NMS süre sınırının parti içindeki kareleri sessizce düşürmesini önler.

`non_max_suppression` partiyi sırayla işler; toplam süre `2 + 0.05 * parti` saniyeyi aşınca kalan
karelerin kutuları boş döner (ultralytics 8.3.28; `predict` üzerinden kapatma ayarı yok). Sınır her
karenin sonucu yazıldıktan sonra denetlendiği için kareleri tek tek vermek hiçbir kareyi düşürmez.
NMS zaten kare başına bağımsız olduğundan sonuç değişmez. İçe aktarmak yeterlidir.
"""

from functools import wraps

from ultralytics.utils import ops


def _per_image(nms):
    @wraps(nms)
    def wrapper(prediction, *args, **kwargs):
        if isinstance(prediction, (list, tuple)):  # (çıkarım çıktısı, kayıp çıktısı)
            prediction = prediction[0]
        return [nms(prediction[i : i + 1], *args, **kwargs)[0] for i in range(len(prediction))]

    return wrapper


if not hasattr(ops.non_max_suppression, "__wrapped__"):
    ops.non_max_suppression = _per_image(ops.non_max_suppression)
